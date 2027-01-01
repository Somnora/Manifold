# The agent harness: Manifold's own coding agent

The agent harness (Phase 119) runs coding and general agent sessions inside
Manifold. A session is driven by any model the `/v1` gateway can reach: a
model served on one of your GPU instances, a model on this computer (llama.cpp,
MLX, Ollama, LM Studio), one on a server of your own (Settings, Your own model
servers), or a frontier API through an alias (Settings, Keys for models). It
works in one of three places, and each of them goes with every model:

- **no workspace**: it can talk, use `manifold_ops` (Manifold's own guarded
  GPU, job and spend operations) and any external MCP tools you give it;
- **a GPU instance** (`remote_gpu`): it reads, edits and runs commands on the
  box, over Manifold's managed SSH connection. While a session is running
  on the instance (a command, a model turn, or a wait for an approval), the
  idle auto-termination does not reap it: the instance's activity reads
  `harness_running`, and the idle window restarts once the session stops.
  The max-lifetime ceiling still applies;
- **a folder on this computer** (`local`): admin only, and off until you
  allow a folder (below). Its commands run in a Docker container or directly
  on this computer, as you pick.

Sessions are stored in Manifold's database. They survive a backend restart,
stream everything they do, stop at an approval gate before anything risky,
checkpoint a git workspace before changing it, and write every command,
file change, Manifold operation, MCP call, approval and rollback to the
audit log (file reads and searches are not audited).

You drive sessions from the dashboard's Workbench page, from the terminal
with `manifold-agent`, over HTTP, or from an agent through the MCP bridge
("From an agent", below). The command that starts `manifold-agent` with your
install is on the Models page, under **Connect Any Agent**; with the Mac app
it is `/Applications/Manifold.app/Contents/MacOS/manifold-backend --agent`.
With `--model <model> --auto-gpu` it first finds a machine for that model, says
what it costs, and serves it there after your yes. It looks at your default
cloud; `--cloud lambda` (or `gcp`, `shadeform`) names another one and
`--cloud all` compares them. Approvals that sessions ask for appear in the Workbench
and behind the **Approvals** button at the top of every page. See "What is not done" at the
end before relying on it.

## Starting a session

Every call needs your API token (`Authorization: Bearer ...`, see
[mcp-setup.md](mcp-setup.md)). Starting a session is an operator action.

```bash
curl -s -X POST http://localhost:8000/harness/sessions \
  -H "Authorization: Bearer $MANIFOLD_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3.8-27B", "workspace_kind": "remote_gpu",
       "instance_id": "<instance id>", "message": "Run the tests and fix the failure"}'
```

`model` is whatever name the gateway routes (`GET /v1/models` lists them).
The other fields, all optional:

| field | meaning |
|---|---|
| `title` | a name for the session (default: the first non-empty line of `message`, else `Agent session on <model>`) |
| `workspace_kind` | `none` (default), `remote_gpu` or `local` |
| `workspace_root` | the folder. Local: a folder you allowed, or one under it ("Local workspaces" below). Remote: under `/workspace/ephemeral` (the default) or `/lambda/nfs/`, and a persistent filesystem there must be mounted |
| `instance_id` | required for `remote_gpu`; the instance must be connected |
| `sandbox` | local only: where commands run, `docker`, `host` or `auto` (default: what `harness.local_sandbox` says). What cannot be had is refused (409) with the reason ("How commands run on this computer" below) |
| `sandbox_image` | local only: the Docker image for them, such as `node:22`. Naming one asks for Docker (default `harness.sandbox_image`, `python:3.12-slim`) |
| `message` | the first message; the run starts at once when it is given (while a rollback of the same workspace, or a merge into it, is in progress, when that ends) |
| `max_output_tokens` | per reply (default `harness.max_output_tokens`, 16384) |
| `context_window` | the context window to assume. When the model server reports its own, the smaller of the two is used; with neither, 200000 for a current model of Claude, OpenAI or Gemini and `harness.default_context_window` (32768) for every other, lowered to what the server read if it is then seen to cut a prompt short |
| `temperature` | 0 to 2. Current models of Claude, OpenAI and Gemini choose their own: it is not sent to them |
| `tool_mode` | `auto` (default), `native` or `fallback` (tool calls written as text, for models without native tool calling). `auto` asks the model's own server whether a prompt with a tool in it is longer than one without: Gemma 3, Phi-4 and others never see the tools of a request, and get `fallback` |
| `token_budget` | pause once this many tokens are used. The only limit that bounds what a paid API bills |
| `spend_limit_usd` | pause once the instances this session launched reach this cost |
| `gated_classes` | approval classes to ADD to `harness.gated_classes` for this session (never remove). The session keeps the resulting set for its life. A fork gates its parent's set plus every class `harness.gated_classes` holds when the fork is made |
| `mcp_servers` | external MCP servers to give it (names from `mcp_servers.json`); needs the admin role unless every server named has `"operators": true` |
| `manifold_ops` | `true` (default) offers the `manifold_ops` tool |
| `note` | why, for the audit log |

An unknown field is refused (422) rather than ignored, so a misspelled
`gated_classes` can never start a session with fewer gates than you asked
for. So is anything the database or JSON cannot hold, in this body and in
every other request body of the backend: text holding a lone UTF-16
surrogate (an unpaired escape such as `\ud83d`) anywhere in it, the title
included (a fork's `title` too); a number that is NaN or infinite (`1e400`
reads as infinite); and a whole number in a field of its own that is
larger than the database can hold (2^63 - 1). Nothing is created.

The system prompt and the tool list are fixed when the session is created
and never change afterwards. That keeps the model server's prefix cache
valid across the whole session, which is most of what makes a local model
fast on long sessions. The one exception: when the model server refuses
tools before the model has replied once (`tool_mode` `auto` or
`native`), the session switches to tool calls written as text once,
appending that protocol to the prompt before anything was cached. It also
means that a change to `AGENTS.md`, to `CLAUDE.md` (`harness.pinned_files`)
or to an MCP server's tools reaches new sessions only.

The prompt also holds the Autopilot project brief (`PUT /project-brief`, the
Autopilot page) as it was when the session was created. Any operator can
write the brief. So a session only an admin may create (a local session, or
one holding an MCP server whose config does not set `"operators": true`)
takes it only when an admin was the last to save it; `GET /project-brief`
shows who that was (`updated_by`, `updated_by_role`). A brief saved before
this version has no recorded writer and is left out of those sessions until
an admin saves it again. Sessions an operator may create take the brief
whoever wrote it. A session that already exists, and every fork of it,
keeps the prompt it was created with.

## Statuses

| status | meaning |
|---|---|
| `idle` | created; nothing asked yet (with `status_reason` `waiting_for_rollback`: a message is queued and its run starts when a rollback of the workspace, or a merge of a helper's work into it, ends) |
| `running` | the model or a tool is working |
| `waiting_approval` | a tool call waits for a human decision in Approvals |
| `paused` | stopped on purpose; `status_reason` says why, and what `resume` does (below) |
| `completed` | the model gave a final answer; send a message to continue |
| `failed` | `status_reason` and `last_error` say why; `resume` retries |
| `cancelled` | ended for good |

The bell rings when a session that worked for two minutes or more is done, and
whenever one fails or pauses without a person having stopped it. It names the
session and the kind of stop, and the machines that are still on and cost money.
It never says more, because every role reads it. A helper does not ring: its
session does. Switch it off under **Settings**, notifications.

`status_reason` for a paused session is one of:

- `interrupted_by_user`, `interrupted_by_restart` (the backend stopped or
  crashed while it ran) or `step_limit_reached` (more than
  `harness.max_steps_per_run` model calls in one run): `resume` continues.
- `repeated_failure`: the model sent the same call `harness.max_repeated_failures`
  times (6 by default, 0 turns this off) and it failed every time, with
  nothing changed in between; `last_error` names the tool. Say what to try
  instead, or `resume` to give it a new set of tries. See "A model that
  repeats itself" below.
- `tool_call_not_run`: three replies in a row tried to call a tool, and no
  call could be run from any of them; `last_error` says what was wrong with
  the last one. `resume` lets the model try again. See "Tool calls written
  as text" below.
- `no_answer`: three replies in a row held neither a finished answer nor a
  tool call, or went round in circles. When they ended at the output limit,
  `last_error` says so; a session with a higher `max_output_tokens` helps
  then.
- `token_budget_reached` or `spend_limit_reached`: raise the limit first, or it
  pauses again at once: under Limits in the Workbench, with `/limit` in
  `manifold-agent`, or with `PUT .../limits`. Then `resume`, or send a message.
- `context_exhausted` (what must be kept no longer fits the context window,
  even after the rest was summarized; `last_error` has both numbers): `resume`
  tries again and pauses again if it still does not fit. Give the session a model
  that reads more ("Another model for a session" below), or fork from an earlier
  step. With Ollama or LM Studio, raise its context length and resume: see
  [local-hub.md](local-hub.md#ollama-and-lm-studio-read-only-4096-tokens-unless-you-say-otherwise).
- `access_revoked` (the session's folder is no longer allowed, or the
  current config no longer allows its sandbox or one of its MCP servers;
  `last_error` says which):
  messages, `resume` and `fork` are refused (409) until an admin restores
  the access. When the server was only closed to operators, they are
  refused (403) to an operator, and an admin may continue the session. A
  revoked MCP server does not block a rollback, which touches only the
  workspace; a revoked local root or sandbox does (409).
  Revoking the key that created a session stops it too: a run in progress
  pauses with `access_revoked` before its next model call or tool call (a
  tool call already approved is refused after the approval, and a
  `manifold_ops` op asks again right before it acts), and messages and
  `resume` are refused (409) with the reason in the answer (a run that
  pauses for it records the reason in `last_error`). A revoked key
  is never restored: an admin can fork the session, which makes the admin
  its creator, to continue the work. Rollback is the caller's own act and
  is not refused for this.

The Workbench shows the reason and what to do about it above the
conversation; `manifold-agent` prints it when a run stops.

### A model that repeats itself

A model can get stuck sending one failing call over and over. Manifold
counts the times the same call (the same tool with the same arguments)
fails while nothing has changed. From the third failure the model is told
so in its status note, with the advice to change something first. At
`harness.max_repeated_failures` the run pauses with `repeated_failure`
instead of spending the rest of its steps.

What does not count, because it is ordinary work:

- the same failing test between edits: any call that may have changed
  something starts the count over, and so does a message from you;
- waiting: a call that took five seconds or more before it failed (`sleep
  30 && curl ...` while a server starts);
- several copies of a call in one reply: they are one attempt.

Reading files in between does not start the count over, since nothing
changed. A call you denied, or left until it expired, does count.

### Tool calls written as text

Some open models write a tool call into their answer instead of making it:
`write_file {"path": "a.py", ...}`, or the call as JSON in a code block. The
same text can also be an example, so Manifold does not run it on sight:

1. The first time, nothing runs, and the model is told so. The Workbench
   shows that note.
2. A call it sends again after that runs, with the same checks and
   approvals as any other call. From then on in that session, a reply that
   ends with such a call is taken as the call.
3. A call with other text after it, or that cannot be read, never runs. The
   model is told what is wrong with it, at most twice in a row. Then the
   session pauses with `tool_call_not_run`.

JSON that is broken only by its quotes (`"old_text": "<a href="/">"`, or a
text in single quotes) is read when there is exactly one way to read it. When
it could mean two things, nothing is guessed: the model is told, and shown a
form of the same call that needs no JSON. A `<harness_status>` block that the
model copied to the start or the end of its reply is dropped.

An answer that tells of a file edit the session already made is left alone,
and the edit is not made again. An empty reply is treated like a call in
text: the model is asked to go on, at most twice in a row, and then the
session pauses with `no_answer`. So is an answer that was cut off at a token
limit: the model is asked for the next tool call, or for the whole answer
once more and shorter.

A small model can also get stuck and write the same words over and over.
Manifold notices that after 6,000 characters (20,000 when it is a whole page
that comes again), stops the reply, which ends the work on the GPU too, and
asks again in the same way. Of the circles only the beginning is kept. What a
model writes into a file is not looked at: a file may have many equal lines.

Calls also arrive as text from every model whose server was started without
the tool-call parser for it. Manifold knows how GLM, Kimi K2, Gemma 4, LFM2,
Llama 4, DeepSeek, MiniMax M2, MiniCPM 5, Nemotron and others write them, and
treats them by the same three rules. It does not read the text forms of
gpt-oss, MiniMax M3 and Inkling: start their servers with their own parser,
which a plan on the Models page does.

Small models do this most. With Qwen2.5-Coder 1.5B every call arrived as
text, in native and in fallback mode; the smaller the model, the more it
helps to pick one that is good at calling tools.

### What a run did

"I changed calc.py and the test passed" is what a model says, and small models
also say it when both of their edits failed and nothing ran. Manifold has the
results of every call, so a session says what they show, beside the model's
answer: below the conversation in the Workbench, after the reply in
`manifold-agent`, and as `did` in the API and the MCP bridge. `did.text` is a
sentence, for example "Wrote no file. The last edit of calc.py failed. Ran no
command." The other fields hold the same as data:

| Field | Meaning |
| --- | --- |
| `files_written` | files its file tools wrote, or that came with a helper's merged work (at most 20; `files_written_not_listed` counts the rest) |
| `failed_edits` | files whose last edit failed, with nothing after it that could have made the change |
| `commands_run`, `commands_failed` | commands that ran, `verify_workspace` included |
| `commands_may_have_written` | true when one of them is not known to leave files alone; `files_written` may then lack some |
| `check` | the last `verify_workspace`: `passed` is `null` when files may have changed after it. `null` when it was not used; a test started with `run_shell` counts as a command |
| `refused`, `unknown` | calls nobody allowed, and calls whose end nobody saw |

It covers the work since your last request, also across a resume. It is `null`
in a session without a workspace. It says nothing about files that a person,
another program or an MCP tool changed meanwhile.

## Following and steering a session

| route | what it does |
|---|---|
| `GET /harness/sessions` | the list, newest first |
| `GET /harness/sessions/{id}` | turns, checkpoints, pending approvals, the commands allowed for the session (`command_allows`, "Allowing a command for the session" below), and `did` ("What a run did" above), and spend, context and cache figures. A figure nobody reported is `null`, never 0 |
| `GET /harness/sessions/{id}/events` | the event feed (below) |
| `POST /harness/sessions/{id}/messages` | `{"content": ...}`. While it runs, the message steers it at the next safe point; at rest it starts a new run. Answers `{queued, started, deferred, inbox_id}`. `deferred: true` means the message waits and its run starts later: a rollback or a merge holds the workspace (the session keeps its status with `status_reason` `waiting_for_rollback`, whichever it is, and the run starts when it ends), or an interrupt is still stopping the session's run (`after_interrupt: true`; a new run starts once it has stopped). While a `cancel: true` interrupt is still stopping the run, a message gets 409. Text holding a lone UTF-16 surrogate (an unpaired escape such as `\ud83d`) gets 422, because it cannot be stored |
| `POST /harness/sessions/{id}/interrupt` | `{"cancel": false}`. Stops the run: the reply so far is kept, a running command is killed, a pending approval expires. Ends `paused`, or `cancelled` with `cancel: true` (a plain interrupt sent while a `cancel: true` is still stopping the run does not undo the cancel). Once the stop is accepted the run starts nothing new (no model request, tool call or approval card). While the call waits (up to 30 s) the run is cancelled again every 0.1 s until it has ended, except while a rollback or a command's stop is finishing. Works while the session is running, waiting for an approval, or holding a message whose run waits for a rollback; 409 in any other state |
| `POST /harness/sessions/{id}/resume` | `{"token_budget"?, "spend_limit_usd"?}`. Continues a paused or failed session, optionally with a new token budget or spend limit |
| `PUT /harness/sessions/{id}/limits` | `{"token_budget"?, "spend_limit_usd"?}`. Sets, raises or (with `null`) takes away a limit, whatever the session is doing; a running one is held to it before its next model call. What is left out stays |
| `PUT /harness/sessions/{id}/model` | `{"model": ..., "context_window"?, "tool_mode"?}`. The session goes on with another model ("Another model for a session" below). 409 while it runs, for a cancelled session, for a helper, and when the model cannot answer now |
| `POST /harness/sessions/{id}/fork` | `{"from_step": N, "title"?, "rollback": false}`. A new idle session with the history up to step N (moved back to the nearest complete step), sharing the same workspace and MCP servers. `"rollback": true` also puts the workspace back to how it was after that step (below). Its gated classes are the parent's plus the current `harness.gated_classes`; its sandbox is the parent's |
| `POST /harness/sessions/{id}/rollback` | `{"checkpoint_id": ...}`. Restores the workspace (below). Without a `checkpoint_id` it undoes the newest change that is not undone yet, so each call goes one step further back; 409 when none is left. `/undo` in `manifold-agent` is this |
| `DELETE /harness/sessions/{id}/command-allows/{allow_id}` | takes back one command allowed for the session: it asks again from its next run. Works while the session runs; a command already started is not stopped |

The event feed is Server-Sent Events by default: each event is an
`id: <n>` line and a `data: <json>` line, with a keep-alive comment every
15 seconds while nothing happens. A stream ends after `max_seconds`
(default 3600) with a comment saying where to reconnect: reconnect with
`?after=<last id>` (a browser EventSource sends `Last-Event-ID`, which works
the same way). The stream does not end when the session settles, because a
session at rest can start again.
`?stream=false` gives a JSON long-poll instead, `{events, next_after, more,
status, status_reason}`, which waits up to `wait_seconds` (at most 300) for
news while the session is busy (running, waiting for an approval, or at
rest with `status_reason` `waiting_for_rollback`) and answers at once
otherwise. One
answer holds at most 500 events, and `more` is true when newer events are
already waiting. `status` is the session's status right now, so a finished
session read from an old cursor (or from `after=0`) says `completed` while
its last events are still unread: keep calling with `after=<next_after>`
until the status is at rest, `status_reason` is not `waiting_for_rollback`,
AND `more` is false.
With `live=false` as well, the long-poll is for a client that pays for every
answer, such as an agent: it leaves out streamed text, and does not answer at
the first event but when the session stops running, when a tool call waits for
an approval, or when `wait_seconds` are over.

Streamed text (`text_delta`, `reasoning_delta`, `tool_output_delta`) is
deleted from the feed once the reply or result holding the full text is
saved, so the feed stays small. A client that reconnects after that reads the
reply from the `assistant_turn` event, which carries it in full. The
`tool_result` event carries `ok`, `summary` (the first 200 characters of the
result), and `spilled_to` and `diff` when present; a tool's full result is
the content of its tool turn in `GET /harness/sessions/{id}`
(`?turns_after=<step>` reads only the newest turns).

Who can do what:

- Anyone with the viewer role can read a session that is not `local`.
- Sending messages, interrupting, resuming, forking, rolling back, and
  allowing a command for the session or taking that back need the operator
  role AND being the session's creator, or the admin role.
- A `local` session's contents are admin-only: its turns, events, approval
  cards and previews, and every command, path, argument and diff. To anyone
  else, reading it (`GET`, the event feed, SSE) answers 404, the session
  list leaves it out, and its cards are hidden from Approvals. Its control
  routes (messages, interrupt, resume, limits, fork, rollback, command-allows)
  answer 403 to a non-admin, which does confirm that the id exists.
  This is a rule of the harness routes, not a wall around this computer.
  Whoever is at it has the dashboard's own terminal, which opens nowhere
  else; and an operator can use the command-line models installed on it,
  which can read files as the backend's user. docs/team-mode.md says how to
  switch both off.
- What a non-admin CAN see of a `local` session: its id, who started it,
  the names of the tools it ran with their `ok` flags, the approval class it
  asked for, and when, in the audit log and the notification bell (both are
  readable by any viewer). Never a command, a path, an argument, a diff or
  the folder.

An interrupt never cuts a `manifold_ops` launch, termination, job
submission, cancel or sync in half: once one has started it is left to finish, and
the audit log records how it really ended (`harness_op` with
`finished_after_interrupt`). The model's result for that call says its
outcome is unknown (`ok: null`), never that it was stopped or failed. When
the backend stops, it waits up to 60 seconds for such an operation before
closing its connections.

When a tool that changes things loses its connection after it started (an
SSH link to a GPU box dropping mid-command), its result says the outcome is
unknown (`ok: null`), never that it failed, and the attempt is still in the
audit log.

When the backend stops, every running session is paused
(`interrupted_by_restart`) and its running command is killed. A workspace
rollback in progress is waited for until it ends, however long that takes
(each of its steps has its own timeout), and the wait is logged every 10
seconds; the database and SSH connections close only after that. A crash is
caught at the next start: the session is paused, its approval cards expire,
and each tool call that had no result gets one saying exactly what is
known, for example that it was running and whether it finished is unknown.
A command the crash left running is killed at that start only when it can
be shown to be the same process (its recorded start time matches). If its
first process has exited but something still runs under its process group
id, nothing is killed, and the result says processes may still be running.
Resume it when you are ready.

## Approvals

Before a tool call in a gated class runs, the session waits
(`waiting_approval`) and a card appears in Approvals with a preview: the
exact command and the sandbox it runs in, the diff a file write would make,
the instance type of a launch and its hourly rate when the provider's price
list has it, the MCP tool and its arguments, or the checkpoint a
`git_rollback` returns to. The bell notification names the session and the
tool, never the command, path or diff: notifications are readable by any
viewer. Nobody deciding within `harness.approval_timeout_seconds` (10
minutes by default) counts as a denial. A denied action does not run, and
the model is told so. You are not asked for a launch that your budget, the
limit on machines or `policy.yaml` would refuse; the model gets that reason at
once. The guards are asked again when it launches.

| class | covers | gated by default |
|---|---|---|
| `shell_mutating` | a command that is not read-only and not destructive: it changes things, uses the network, or builds and tests (builds and tests are free in the Docker sandbox) | yes |
| `shell_destructive` | `rm -r`, `git reset --hard`, force pushes, disk tools, ... | yes |
| `gpu_spend` | `manifold_ops` `launch_gpu` and `run_job`, also with a machine only for that job | yes |
| `external_mcp_write` | an external MCP tool not listed in its server's `auto_approve` | always |
| `file_write` | `edit_file`, `write_file`, `git_rollback` | no, but see below |

Two gates hold whatever `gated_classes` says:

- a command on this computer (`local` workspace, host sandbox) that is not
  plainly read-only, and
- an external MCP tool its server's `auto_approve` does not list.

The first has one exception, and it is a person's choice, not a setting: a
command you allowed for the session, next.

### A machine for one job

`run_job` with `auto_manage: true` rents a GPU only for that job. Its card
shows the type, region, filesystem, cloud and hourly price. After your yes
Manifold launches exactly that type, runs the job, saves its files to the
filesystem and terminates the machine, even when the session has ended
meanwhile. A type without capacity is waited for. The machine counts towards
the session's spend limit, which is asked again right before the launch: when
other jobs used it up in between, the job fails and nothing is launched.

### Files for a job, and what it wrote

A job reads its script and its data from the filesystem of its machine, not from
the session's folder. With `files` in `run_job` the agent sends them along:
`{"scripts/train.py": "train.py"}` is the place on the filesystem and the file in
the session's folder. A folder goes as well: `{"scripts/": "."}` puts all of the
session's folder `project` into `scripts/project`. The card names each file with
its size, and they are read after your yes, as they are then. No machine has to run for that: Manifold keeps
them until the job starts. A file that was in that place before is kept under
another name.

- At most 50 files or folders a job, and 64 MB for each. A larger one goes with
  the job on the Jobs page. A folder has at most 500 files.
- Of a folder, these are not sent: what git ignores, `.git`, `.env` and its like,
  links, and a repository inside it. The card and the agent's answer name them,
  because an ignored `data/` is often what the job would have read.
- When a Python script goes alone and imports a file or folder beside it, the card
  and the answer name that too: "it imports model.py, not sent".
- A folder cannot take the place of one that all jobs use, like `scripts` or
  `datasets`: it needs a name in there.
- Only what the agent may read in its folder: nothing from outside it, nothing
  from `.git`.
- When a job names `scripts/train.py`, the folder has a `train.py` and the agent
  did not say `files`, nothing is queued and the agent is told how to send it.
  `files: {}` says that the one on the filesystem is meant.

`copy_results: true` copies what the job wrote to this computer when it has
succeeded, into `~/Manifold/results` (`tasks.results_dir` in config.yaml).
`get_job_results` lists them for the agent, and shows the text of one with `file`.
That works after the machine has ended, and only for jobs of the same person. So an
agent can write a script, run it on a GPU, read the numbers and go on.

`list_files` says what lies in one folder of a filesystem, so that an agent finds
the data that a job reads and does not guess its name. It asks a connected machine
that has the filesystem, and otherwise Lambda's storage, which needs the S3 keys
(Settings, S3 storage keys). It never asks for approval.

### Allowing a command for the session

An agent that edits and tests runs the same test command over and over, and
without Docker each run asks. On such a card you can choose **Allow for
session** instead of Approve. It approves the command and stops asking for
it: the same text, in the same folder and sandbox, in this session. A
different flag, an extra space or another folder asks again.

**Know what you are allowing.** The command's text is fixed; what it does is
not. `pytest -q`, `npm test` or `make` runs whatever the project's files say
at that moment, and the agent edits those files. Once `pytest -q` is
allowed, the agent can change a test and run it with your user's rights,
and no card will show you that first. Without Docker nothing contains it.
Allow a command only in a session whose edits you would let run, and use
Approve when you want to look each time.

- **Offered** only for a shell command (`run_shell`, `verify_workspace`)
  classified `build_test` or `mutating`. Never for one classified `network`
  or `destructive` (best effort, see "Limits, and who may decide"), a file
  write, GPU spend, an MCP tool or a rollback: those are decided one at a
  time. Never when the card had to change how the command is shown
  (`preview_notes`).
- **Who.** The session's creator or an admin. For a `local` session, an
  admin only. On other sessions any operator can still approve a card once,
  as before.
- **How long.** As long as the session exists, backend restarts included,
  until you revoke it. A fork and a subagent are sessions of their own and
  start with none. An allow stops counting when the key of the person who
  gave it is revoked.
- **Seen.** The Workbench lists the session's allowed commands under "Runs
  Without Asking" with a Revoke button, and marks each result that ran this
  way. `manifold-agent` offers `[s]` on the card, prints a line for each
  run it did not ask about, and lists and revokes with `/allows`.
- **Recorded.** Granting, revoking and every run that skipped a card are in
  the audit log (`harness_command_allow_granted`, `_revoked`, `_used`),
  with the session and the allow's id but never the command: the log is
  readable by viewers. The session's own events (`command_allow_granted`,
  `command_allow_revoked`, `approval_skipped`) carry the details.

Over HTTP: a card that can be allowed carries `"session_allow": true` in its
`args`; decide it with `POST /approvals/{id}` and `{"approve": true,
"allow_for_session": true}`. For any other card that answers 422 and the
card stays pending.

### File writes

`file_write` is off by default because every write is checkpointed first and
can be undone. A write that cannot be undone still asks: when the workspace
is not a git repository (or not its top level), or the file is git-ignored,
inside a nested repository, or an untracked file larger than
`harness.checkpoint_max_file_bytes`, or when the file exists and the step's
own checkpoint does not hold it (ignored or too large when the step began,
whatever the ignore rules say now, or named with other letter case than the
checkpoint holds: on macOS `readme.md` opens README.md, and after a
case-only rename git does not notice (README.md renamed to Readme.md) the
disk says Readme.md, but a checkpoint holds the file as README.md only; a file an earlier `write_file` of the same step
created is the exception). A write is judged again just before it runs and
refused if it lost that coverage in between. The refusal says what the next
call will do: it is judged again from the start, asks first only if a
rollback still could not undo it, and otherwise runs; a name in other letter
case has to be given as the checkpoint holds it: where git treats the disk
as ignoring letter case (`core.ignorecase`), the refusal names that
spelling; otherwise it says to use the name exactly as `glob_files` lists
it. A write the system
refused before changing anything (no permission, a read-only disk) is a
plain failure. A `write_file` or `edit_file` that fails after it began
changing the file (a full disk, the program on a GPU box dying) reports an
unknown outcome (`ok: null`) and is still audited: the old content may be
gone.

### Limits, and who may decide

Turning `shell_mutating` off while keeping `shell_destructive` is not a
security boundary. The classifier guarantees only that nothing outside its
read-only allowlist is treated as read-only; telling destructive commands
apart from ordinary ones is best effort (`x=rm; $x -rf /` is only seen as
mutating).

Deciding a card needs the admin role when it belongs to a `local` session
(approving it runs the command on this computer), or when it is an MCP call
to a server whose config does not say `"operators": true`. Autopilot's
cards are unchanged.

## Local workspaces

Local sessions are off until you allow a folder. That folder and anything
under it can then be a workspace, for an admin. Two ways to allow one:

- **In the app.** Settings, "Folders Agents May Work In", or type the path
  in the Workbench's **New session** form and choose **Allow this folder**. It
  counts at once and survives a restart. Remove it in Settings: a session
  working there stops before its next tool call (`access_revoked`); a
  command already running is not stopped by it.
- **In config.yaml**, which is read when the backend starts, so restart it
  after a change:

  ```yaml
  harness:
    local_roots:
      - ~/code/my-project      # this folder and anything under it
  ```

Both lists count together. A folder can only be added in the app from the
computer Manifold runs on, whatever key the caller has: in team mode an
admin may be anywhere, and this opens a folder on your machine. Removing
one works from anywhere. There is no MCP tool for either, on purpose: an
agent should not widen what agents may touch.

A folder added in the app is kept as its real path. If that path later
becomes a symlink (or goes through one), it stops counting, and Settings
says where it leads now. A symlink in `local_roots` is followed.

Over HTTP: `GET /harness/local-folders`, `POST /harness/local-folders` with
`{"path": "..."}` and `DELETE /harness/local-folders/{id}`, all admin only.
Folder paths are kept out of everything a viewer can read: the audit log
names a folder by its id.

Refused whatever either list says:

- `/`, your home folder itself, and any folder that contains it;
- Manifold's data folder, the folder holding its database, and Manifold's
  own backend folder, including any folder that contains one of them or
  sits inside one. The checkout Manifold runs from can therefore never be a
  workspace: it contains the backend folder. In development it is the data
  folder too, so nothing inside it can be a workspace until
  `MANIFOLD_DATA_DIR` points elsewhere; after that, a subfolder outside
  `backend/` (such as `dashboard/`) can;
- a folder that holds the file Manifold's `.env`, its research-key file,
  its database or its MCP servers file (`harness.mcp_servers_file`) really
  is: the target of a symlink that leads outside the data folder, or, for
  the MCP servers file, an absolute path placed inside the folder;
- everything when the backend has no API token (an open backend has no
  auth, so a web page could reach it and drive commands on this computer),
  in mock mode, and on Windows;
- a folder that is itself a git directory, or lies inside one (a bare
  repository or mirror, a worktree kept inside a bare repository, anything
  under `.git`), on this computer and on a GPU box. For a git directory
  itself, open a work tree of the repository instead; for a folder inside
  one, use a work tree kept outside that git directory (`git worktree add`
  with a path outside it).

### How commands run on this computer

Whoever starts a local session picks one of two places, and the session
keeps it for its life. Its helpers and its forks run in the same place.

| | In a Docker container (`docker`) | Directly on this computer (`host`) |
|---|---|---|
| Sees | only the workspace folder | what you see |
| Network | none | yours |
| Programs | only those in its image | yours |
| Builds and tests | run without asking | ask first |
| Other commands that change something | ask first | ask first |

Pick it in the Workbench's new-session form ("Where commands run"), with
`manifold-agent --sandbox docker|host` and `--sandbox-image IMAGE`, or with
`sandbox` and `sandbox_image` in `POST /harness/sessions` and the MCP tool
`harness_start_session`. What you pick is what you get: if it cannot be had
the session is refused with the reason, never started in the other place.

**The image** must already hold what the project needs, because nothing can
be installed without a network: `node:22` for a Node project, or an image
you built with the project's packages. The default, `python:3.12-slim`, has
Python and little else (no git, no pytest, no Node). An image this computer
does not have is downloaded once, before the first command, outside that
command's time limit. The image needs `bash`, `sh` and `timeout` (every
Debian or Ubuntu based image has them; Alpine images need `bash` added).
What the image would normally start is not started.

When nothing is picked, or `auto` is, `harness.local_sandbox` in config.yaml
decides. It is also the limit on what can be picked:

- `auto` (default): in Docker when Docker is usable, otherwise on this
  machine. Both can be picked.
- `docker`: Docker or no local sessions. A host session created earlier
  stops with `access_revoked`.
- `host`: never Docker.

`GET /harness/sandbox` (admin only) says what can be picked now, why not
where it cannot, what `auto` would give and the default image.

**Without Docker (today's default on a Mac without Docker installed)**,
commands run directly on this computer, in the workspace folder, with an
environment that keeps only `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`
and `TMPDIR` (Manifold's own secrets are never passed on). Commands run in a
pinned UTF-8 locale (`C.UTF-8` or `en_US.UTF-8`, `C` when neither exists),
never the backend's `LANG` or `LC_ALL`, on this computer, on a GPU box and in
Docker: under some legacy locales bash splits a command differently from
how Manifold read it. On a GPU box and in Docker the command runs in a
login shell, so the box's (or image's) profile runs first. In Docker,
Manifold records the image's own `PATH` (its `ENV PATH`) before the profile
runs and puts it back in front of the profile's afterwards, so a toolchain
the image put on its PATH (`/usr/local/go/bin`, `/usr/local/cargo/bin`,
`/opt/conda/bin`, a venv's `bin`) is still found when the image's
`/etc/profile` resets PATH, as Debian's does; on a GPU box the profile's
PATH is used as it is. After it,
Manifold puts back what it judged the command against. It returns to the
command's folder: if it cannot, the command does not run and exits 125. It
keeps only the absolute entries of `PATH` and `LD_LIBRARY_PATH` (the
second split on `;` as well as `:`, as the loader splits it), so an empty
entry a profile added (`export PATH="$X:$PATH"` with X unset) cannot
run or load a file from the workspace. It also turns off the shell options
a profile may have turned on that change what a command means
(`cdable_vars`, `autocd`, `cdspell`, `dotglob`, `extglob`, `failglob`,
`globstar`, `nocaseglob`, `nocasematch`, `nullglob`, `expand_aliases`, and
`set -f`, `-k`, `-P`, `-o posix`), so `cd HOME` cannot change into the home
folder when Manifold judged it as a folder in the workspace; a profile's
aliases are therefore not expanded in the command, as in any
non-interactive bash. If the profile made one of the variables Manifold
resets after it read-only (`readonly CDPATH=...`, or PATH,
LD_LIBRARY_PATH, the locale variables, `GIT_CONFIG_PARAMETERS`), the command is not run: it ends
with exit 125 and the line `manifold: the login profile made one of these
variables read-only ...; nothing was run` on stderr. On a GPU box the
command must also
prove it started: the line right after the profile clears a start mark that
Manifold set before it. When the mark is still set at the end, Manifold
saw no record that the command started, so the result says "whether the
command ran is not known" with no exit code, never the profile's exit
status as the command's. `verify_workspace` then says "NO VERDICT" and
reads no counts from the output (it is still shown). The result's `ok` and
`started` fields, `verify_workspace`'s `passed`, and the audit row's `ok`
and `started` are null (unknown), never false. The usual cause is a
profile that never hands control back (one that runs `exec zsh` or `exit`,
or never finishes); a command that writes into the start mark itself looks
the same, which is why the result does not say the command did not run.
Processes left running in that case are reported without saying who
started them, and an interrupt in that case says the command may have
partly run.
Only plainly read-only commands run without asking: `ls`, `cat`, `head`,
`tail`, `wc`, `grep`, `rg`, `find`, `tree`, `stat`, `file`, `du`, `df`,
`sort`, `uniq`, `cut`, `tr`, `jq`, `cmp`, `echo`, `printf`, `pwd`, `cd`,
`test`, `[`, `which`, `type`, `date`, `whoami`, `id`, `uname`, `nvidia-smi`,
`true`, `false`, each with a fixed set of options, and only when every path
the command names is inside the workspace and outside `.git`. A command
that walks folders by itself is judged by where it starts: `find .`,
`ls -aR`, `tree -a` and `du -a` started at the workspace root run without
asking, and they print the names, sizes and times of what is inside `.git`
and any other git directory there (branch and tag names, hook file names,
object ids), never the contents of a file in one. Every word a tool may
open counts as a path: macOS `cat`, `head`, `ls`, `wc`, `uniq` and similar
tools read options only up to the first file, so in `cat notes.txt --` the
`--` is a file name, and `ls -` lists a folder named `-`. `uniq` with a
second word (its output file) is never read-only, and a command with many
chained `cd`s asks. A word bash expands as a glob counts too, even in `echo`
or `printf`: `echo ~/.ssh/*`, `echo ../*` and `printf '%s\n' .git/*` read a
folder to expand it, so they ask (a glob with no `/`, like `echo *`, reads
only the working folder and does not). `tail +1f FILE`, the old spelling of
`tail -f`, is never read-only; use `tail -n +N`. `type` runs without
asking only as `type -t NAME` (prints what kind of command NAME is) or
`type -P NAME` (prints its path on PATH); a plain `type NAME` asks, because
it prints the whole body of a shell function, and on a GPU box or in Docker
the login profile defines functions from files outside the workspace.
`tree` takes `-L N` and
`-I PATTERN` only as separate words (`tree -aL 2`, not `tree -L2`): tree
reads the letters after them as more options. `printf` with `%n` in its
format asks (in bash it sets a variable). So does an unquoted `~` anywhere
but in a file path (`echo ~`, `grep ~ f`, a jq filter): bash replaces it
after Manifold read the command, so quote it. Everything else asks
first: tests, builds, `git`, interpreters (`python`, `node`, `sed`, `awk`),
anything with `$(...)`, a redirect to a file, or a variable. A shell `rg`
or `grep -r` asks when it starts in a git directory or in a folder that
holds one anywhere below it: the repository root (`.git`), a folder with a
nested clone, a bare mirror. For one command Manifold looks through at
most 20,000 folders and for at most 2 seconds in all, shared by every
folder the command names; past that the folders it did not finish ask. The card then says it "could not
check every folder"; it says "reads a git directory" only when one was
found. It says the same when a folder below the start could not be listed
at all because its full path is longer than the system allows. On a GPU box
without `python3` every recursive search asks, and the card says Manifold
cannot check on that instance. There a command that names a path which does
not exist asks too, and `read_file` says such a path "could not be
resolved": without `python3` the box cannot tell a missing path from one it
could not look up. Nor can it read where a symlink's target leads, so there
a command naming any path through a symlink asks too, `read_file` refuses
such a path ("it passes through a symlink"), and a workspace root given by
a path through a symlink is refused: give its real path. The model's `grep_search` tool is the search that
never asks and never reads a git directory. A path with `..` directly after
a symlinked folder (`link/../x`, or `cd link && cat ../x`) asks: bash's `cd`
and the program read it differently. The approval card's reason says which
operand asked and why: "reads outside the workspace: .git/config (a git
directory)", "(a glob or expansion: cannot tell what it reads)" "(`..`
after a symlink: cannot tell what it reads)", "(a /proc or /dev name:
cannot tell what it reads)" or "(the path could not be looked up: cannot
tell what it reads)". The last is for a path Manifold could not resolve:
its full path is longer than the system allows (about 1,000 characters on
macOS, 4,000 on Linux), a folder on it cannot be searched, it passes
through more symlinks than the system follows (32 on macOS, 40 on Linux; a
loop included), or the paths of one command together pass through more
than 200,000 names, the names of a symlink's target counted each time the
link is passed. In that last case the paths looked up before the limit are
judged as usual and the rest ask. The file tools refuse such
a path with "could not be resolved". Docker follows the same rules: a path
with a glob or expansion character, or one that resolves outside the
workspace, asks there too, even the container's own files
(`cat /etc/os-release`, `ls ..`). Manifold resolves paths on this computer,
and the container's kernel and image can lead a path that is outside here
back into the workspace (`/proc/self/cwd/..`, an image symlink like
`/var/run`), so the card says "as this computer resolves it". A path through
`/proc` or `/dev` (`/proc/self/cwd`, `/dev/fd/3`) asks everywhere: those
names mean the folders of whichever process opens them. That includes a
path that reaches them through a symlink: a link in the workspace whose
target goes through `/proc` or `/dev` (`a -> /proc/self/cwd/...`,
`log -> /dev/null`) asks with the same words, and the file tools refuse it
with "could not be resolved". A workspace that itself lies under `/dev`
(such as `/dev/shm`) therefore asks for every symlink in it. Comments and here-documents are read
the way bash reads them, so text after a `#` cannot hide a command. A
command is never read-only, so it asks first on the host, when it has a line
continuation (backslash-newline), a backslash as its last character, text
written directly after the `-` of `<&-` or `>&-`, `$'...'` or `$"..."` quoting, a background
job (`cmd &`), a number too large for a file descriptor directly before
`<` or `>` (bash 3.2 and bash 5 read it differently), a non-ASCII character
directly before `\`, `|` or a backquote, a `$` directly before a non-ASCII character, a NUL, a carriage
return or another control character, or more than 4096 characters;
commands longer than 16384 characters are refused. If the classifier fails,
the command does not run.

Each command runs in its own process session. When it ends, times out or
is interrupted, everything still in that session is stopped, on this
machine and on a GPU box, including children that moved to a process group
of their own (GNU `timeout`, `set -m` jobs, `cmd &`). On a GPU box and in
Docker the login profile runs in the same session first, so what is
stopped may include background processes the profile started; the note
then says the command or the login profile started them, and that
Manifold cannot tell which. The timeout counts
the command itself, not background jobs holding its output. A process that
left the session (`setsid`, a daemon's double fork, a build tool's
background server) is not stopped; when it still holds the command's
output the result says so (`escaped`), the call does not wait for it, and
an interrupt is then not reported as a confirmed stop. A GPU-box command
interrupted before it started does not run, then or later. When the
interrupt came before the box answered the request to start it, the
command never got the one-time code it needs to run, so the result says it
did not run (`ok` false, audit `started` false). When the interrupt reached
the box after that, the result does not say it never started: the mark the
box leaves when it refuses could also be written by a command that ran, so
the interrupt is reported as a stop that may have come after part of the
command ran (`ok` false: the command did not finish), and never with the
refusal's code as an exit code. When the stop finds the command's process
already exited and no exit code was kept (a start mark still set, a
`.refused` mark, an end line not read), the result says the command's
process had already exited and what the command did is not known, with
`ok` null; if the stop found
nothing yet to stop, it says whether the command stopped is unknown. A command that had already
ended when the interrupt arrived keeps its exit code in the result (not its
output), on this computer wherever the interrupt lands after the command's
own exit. A stop that finds a detached process still holding the output
says so instead of claiming everything stopped. In Docker the container's
end stops everything. Use `manifold_ops` for long-running servers.

The model's `grep_search` searches exactly the files `glob_files` lists
(its `glob` matched relative to `path`, as `glob_files` matches its
pattern): in a git repository, tracked files (ignored or not) and untracked
files git does not ignore, dotfiles included; elsewhere every file except
under `node_modules`, `.venv` and `__pycache__`. Never anything inside a
git directory (see below), binary files or symlinks. `path` can also name one
file, which is searched even if git ignores it. On a GPU box without
`rg` it uses `grep -E` on the same files, and the result says so. On this
machine without `rg` it reads whole files in Python; a line over 16 MB, or
a file it cannot read, makes the result incomplete, never "No matches". A
file whose name holds a line break is not given to `rg` or `grep` (its name
could forge a match in another file); the result is then marked incomplete. In a `glob_files` pattern, `**` as a whole segment crosses directories
(elsewhere it is `*`), and a pattern is at most 1,000 characters. Manifold's
own file operations on a GPU box run `python3 -I` from `/`, so nothing in
the workspace is loaded as code.

When `old_text` is in the file once, but indented as a whole by more or less,
`edit_file` makes the edit with the file's indentation and moves `new_text` by
the same amount; the result says so. The lines must be indented towards each
other as in the file, and there must be one such place only. The approval card
and the diff show the text as it is written.

When `edit_file` cannot find `old_text`, it shows the file's own lines at the
closest place, at most 40 of them, for the model to copy from, and names up to
two other similar lines. If comparing takes longer than 0.5 s (a
large file of long, similar lines), it says no hint was computed. That work,
and every diff, runs off the backend's event loop. An edit's result reports
the line numbers of at most its first 100 replacements. For a file whose
two versions have more than 20,000 lines together, the diff is built in one
pass. For `edit_file`, each replacement is its own small change, found from
where it matched. For `write_file`, the lines both versions share at the
start and end are context, and everything between is one change, shown as
old line, new line, old line, new line, and so on, so a cut card or result
still shows the new text from the start of the change. Both diffs
are exact, in the shape `git diff` prints, so `git apply` and `patch` both
apply them: a line without its newline (only a file's last line can lack
one) is the last line of its own side of the diff, old or new, and its
`\ No newline at end of file` marker comes right after it. In
`write_file`'s one change, that puts a new last line without a newline at
the very end of the diff, after every removed line. So when the change's
first added line, or a new last line without a newline, ends more than
4 KB or 100 lines into the diff, where a cut may not reach it, the card's
`note` and the result's `diff_note` quote its first 200 characters. When one may show an unchanged line as removed and added, the
card says so before the diff (`note`), and the model's result says so too
(`diff_note`). An `edit_file` card also says how many places change
(`replacements`). A card's diff is cut at 8 KB, and a result's diff at 200
lines or 64 KB. A cut diff says how many of its changed lines were cut off, and how many
of those are removed lines and how many added lines. At 20,000 lines or
fewer the diff is difflib's, which shows all of a change's removed lines
before its added lines, so a card for a change larger than about 8 KB may
show only removed lines; the cut then says how many added lines it does not
show.
An `edit_file` whose result would be larger than 4 MB (the largest file it
edits) is refused before anything is built, and the refusal gives the size
it would have. A host shell card lists at most 200 of the files the session
changed and counts the rest (`files_changed_by_session_not_listed`).

**With Docker**, a command runs in a fresh container of the session's
image that sees only the workspace, with every git
directory in it (the root's `.git`, nested repositories, an in-root gitfile
target, bare repositories) and every gitfile (`.git` as a file: worktrees,
submodules) mounted read-only, found again before each command. A `.git`
that is a symlink refuses the command. The docker sandbox also refuses to
run ("cannot look inside ...") when it could not look at something that may
be or hold a git directory: a folder of yours it cannot list, a folder it
can list but not search, a folder whose full path is at or within about ten
characters of the longest the system allows, or a `.git` whose gitfile,
commondir or target folder it cannot read. One case is skipped, not
refused: a folder owned by another user that you may not list, because the
container runs as you and cannot read or write there either.
Only one sandbox container runs at
a time per workspace (a folder and every folder inside it or around it),
across sessions and within one: Manifold hands every mounted path to Docker
by name, and Docker follows a symlink when it mounts, so no other container
that could swap a folder may be running while a command's mounts are found
and made. A command waits, silently, until the other one ends; if a
container's end could not be confirmed (its CLI died or failed and
`docker kill` did too), its folder stays busy until the
container's own time limit must have ended it (the command's timeout plus
20 seconds). When Docker never made the container (it stopped, or the image
is gone), the result says that nothing was run and gives Docker's reason,
and the next command can start at once. A command, in Docker or on this computer, is also refused when
its workspace folder is gone or a folder on its path was replaced by a
symlink. If one cannot be mounted (a comma in its path, a folder it cannot
read, more than 300,000 folders or 20 seconds to check), the command is
refused. The container has no network, no capabilities, a 4 GB memory cap
and a 512-process cap, and runs as your user. A command that is
killed at the memory cap says so in its result. Builds and tests run there
without asking. Their fix modes do not (`--fix`, `--fix-only`,
`--unsafe-fixes`, `ruff check --add-noqa` or an inline
`--config 'fix = true'`, `jest`/`vitest -u` in any spelling such as `--u`
or `-iu`, pytest's `--snapshot-update`, `--force-regen`, `--regen-all` and
`--inline-snapshot=fix` or `--inline-snapshot fix`, `go test -update`): those edit files and ask like
any other change. This list is best effort: a project's own script or
config (`fix = true` in pyproject.toml) can rewrite files with no flag. A formatter counts as a check only when the
flag comes first (`black --check .`, `ruff format --check .`,
`cargo fmt --check`, `cargo fmt -- --check`); written later it can be
another option's value. `pytest -o addopts=...` asks, because pytest reads
more options inside it, and so does a glob that could expand to an option
name (`eslint *`; `eslint src/*.js` is fine). When the workspace is the top level
of a git repository, a build or test run is checkpointed first like any
other change, so what it changes can be rolled back, except git-ignored
files (build output such as `dist/`, a `.env`), nested repositories and
untracked files larger than `harness.checkpoint_max_file_bytes`. In a
folder that is not a git repository, or a subfolder of one, there are no
checkpoints: builds and tests still run without asking, and nothing they
change can be undone. After a checkpoint fails, the rest of that run
takes no more checkpoints (the event feed says `checkpoint_unavailable`),
so its builds and tests then run without one. Other
changes still ask while `shell_mutating` is gated (destructive ones while
`shell_destructive` is). Container code can still create a new `.git` in a
writable folder, which your own git would then use there. A
command the shell reports it could not find (exit 127 with bash's
"command not found", dash's or busybox's "not found" line, or `env`'s "No
such file or directory") gets a result that starts
with "'<program>' is not available in sandbox image" and keeps the
command's output after it; any other exit 127 is reported as an ordinary
exit 127. Manifold's own git and file operations still run on this computer.
Every push runs these promises against a real Docker on Linux
(`tests/test_harness_docker_real.py`, the `docker` job); Docker Desktop on a
Mac is not tested.

The model's own git commands in `run_shell` are never treated as
read-only, because a repository's config can make git run programs: on
this computer without Docker they ask whatever `gated_classes` says, and in
Docker or on a GPU instance they ask while `shell_mutating` is gated (the
default). One you allowed for the session runs whatever the repository's
config and hooks say by then. The model
has `git_status` and `git_diff` tools instead, which run git in a hardened
way: no hooks, no filters, no external diff programs, no fsmonitor, and
nothing that rewrites the real index.

Manifold's own git works on the repository it found when the session was
created, and keeps it across a backend restart. If the root's `.git` no
longer leads there (something rewrote it), `git_status`, `git_diff` and
checkpoints refuse rather than follow it, and `git_status` and `git_diff`
are refused in any run whose checkpoints are off. If Manifold cannot follow
the root's `.git` to the repository git reports when the session starts,
its git tools and checkpoints are off for that workspace, with that reason.

Manifold's own file tools (`read_file`, `write_file`, `edit_file`,
`glob_files`, `grep_search`) and its checkpoints never list, search, read,
write, save or roll back anything inside a git directory, under any name
(shell commands follow the rules above): `.git` in any letter case,
or any folder git would take for one (`HEAD` with `objects/` and `refs/`,
or a `commondir` file), such as `--separate-git-dir <root>/.gitdata`, the
`.bare` layout or a bare mirror. No write may give a folder that shape.
A project's bare-repository test fixtures are therefore invisible to the
file tools and to checkpoints.

On a GPU instance commands run on the box over SSH, in the workspace
folder, under a timeout that also holds if the backend dies. Builds and
tests ask there too (while `shell_mutating` is gated): a GPU box has the
network and more than the repository, which are the two things that made
them safe in the Docker sandbox.

## Checkpoints and rollback

When the workspace root is the top level of a git repository, the session
saves a checkpoint before the first change of each step: a commit of the
whole working tree (tracked and untracked files, minus ignored files,
nested repositories, anything inside a git directory whatever its name,
and untracked files larger than `harness.checkpoint_max_file_bytes`)
stored under
`refs/manifold/checkpoints/<session>/<step>`. Making one never touches your
branches, `HEAD`, the index, the stash or `git log`, and runs no hook or
filter your repository configures. Files and folders that your user may not
read (a container that runs as root makes such files) are left out too: the
checkpoint names them, and going back to it never changes or deletes them, nor
a file that was too large to save. `sudo chown -R $USER <path>` makes them
yours, and the next checkpoint has them. In a local workspace Manifold reads each
file itself for a checkpoint, never following a symlink, so a file swapped
for a symlink while the checkpoint is taken is saved as that symlink, never
as the file it points to. The same holds for `read_file`, `write_file`,
`edit_file` and every file a rollback writes or removes (locally, and on a
GPU box for the rollback's writes and removals): the file is reached one
folder at a time from the workspace root, never following a symlink, and
acted on in the folder that was checked, so a folder swapped for a symlink
while Manifold is working (for example by a command in another session's
sandbox) is refused, never followed. Some readers still open files by name
and can follow such a swap while they run: `grep_search`, and Manifold's
own git where it reads the working tree (`git_status`, the per-step status
reminder, `git_diff`'s view of uncommitted changes, and the `.gitignore`
files git reads while it lists untracked files for a checkpoint). None of
them stores a file's bytes in a checkpoint.

In a local workspace this holds for the workspace folder itself and every
folder above it too: when a session's workspace is opened, Manifold records
which folder it is (reached from `/` without following any symlink), and
every file operation, checkpoint, git call, command and sandbox mount checks
that it is still that folder. If another real folder is now at the path
(moved into its place, or re-created), every tool, checkpoint and rollback
refuses with "... is no longer the folder this session was opened on"; it
works again once the original folder is back. If the folder is gone, or it
or a folder above it became a symlink, the session pauses with
`access_revoked` instead, and `last_error` says "... does not exist" or
"... now resolves to ..."; `resume` works once the folder is back. A volume
that was ejected and mounted again (an external drive, a disk image, a
network share) is the same folder and keeps working. A fork checks the same
folder as the session it was forked from. After a backend restart, the
folder at the stored path is recorded afresh on first use, which is the way
back for a folder that was re-created or re-cloned. A GPU box's root is not
checked this way.

A rollback (`POST .../rollback`, or the model's own `git_rollback` tool)
puts the files back exactly as they were at that checkpoint, byte for byte.
It first saves the current state as another checkpoint, so a rollback can
itself be undone. In the Workbench the saved states stand under "Go back", and
the page says which files were put back and which could not be. Ignored files are never deleted, nested repositories
are skipped, and nothing inside a git directory is restored or removed
(even from a checkpoint taken before that rule; the result lists those
folders as `skipped_git_dirs`). Every session sharing the workspace is
told at its next turn. Two sessions share a workspace when they are of the
same kind on the same instance and one root is the other or lies inside it
(a session on a subfolder of a repository shares it with a session on the
repository). A sharer whose root is a different folder is told that the
file names in the note are relative to the rolled-back root. Sessions on
GPU instances whose roots are on a persistent filesystem path (under
`/lambda/nfs`) also share by path across instances, because several
instances can mount one filesystem there. Whether they mount the same
filesystem is not checked, so two that do not are still treated as
sharing. A sharer on another instance is told that its workspace may share
files with the rolled-back root.
The note names the checkpoint's session and who rolled back: a user, or
`the agent of session <id>` for `git_rollback`.
A rollback is refused while any session sharing the workspace (as defined
above) is running
or waiting for an approval, and while one is in progress a message to a
session on that workspace starts its run only after the rollback ends (a
resume, another rollback or a fork with rollback is refused until then).
Meanwhile that session shows `status_reason` `waiting_for_rollback`; an
interrupt drops the waiting run and keeps the message for a later resume.
A merge of a helper's work into the workspace (see "Helpers" below) holds it
the same way and shows the same `status_reason`.
Its result lists exactly what it did: `restored_files`, `removed_files`, and
`uncertain_files`, the files a failed write or a dropped connection may have
changed (a write replaces the old file, so a full disk can leave it missing
or partly written). A rollback that stops part way because the instance's
connection drops also reports `incomplete`. `performed` is false only when
no file was changed. A batch of writes that never reached a GPU box (its
connection was already down) is not listed as uncertain. An interrupt, a
cancelled request or a backend shutdown never cuts a rollback in half: it
is left to finish, and when it ends it records the checkpoint it saved
first (which undoes it) and tells the sessions sharing the workspace. If
the interrupted run could wait for it, the `git_rollback` result is its
full result followed by a line saying the session was interrupted. If the
run stopped waiting first (a second interrupt, or a shutdown after an
interrupt), the result says only that the rollback was left to finish and
its outcome was not yet known; when the rollback ends, the session gets a
note with its real result (what it changed, or that it was refused and
changed nothing). A graceful shutdown waits for every rollback in progress
to finish. Quitting the desktop app or killing the backend does not wait:
a rollback in progress then stops part way. The state before it is a
checkpoint of the session already, and at its next start Manifold tells every
session in that folder that some files may have been put back and others not,
with the checkpoint that finishes it and the one that undoes it. The bell says
it to you, with a link to the session.
A merge is left to finish, and is waited for, the same way.

When the folder is not a git repository, or is a subfolder of one, there
are no checkpoints: `git_status`, `git_diff` and `git_rollback` are not
offered, and every file write asks first. In the Docker sandbox, builds and
tests still run there without asking, and nothing they change can be
undone. The harness never runs `git init` for you.

## Helpers

A session created with `"swarm": true` ("Let it start helpers" in the
Workbench) may start helpers, called subagents in the API: sessions of their
own that work at the same time, each with a role, a goal and, if you like,
another model or a LoRA adapter. The model gets the tools `spawn_subagent`,
`message_subagent`, `wait_subagents`, `integrate_subagent_diff` and
`cancel_subagent`. An outside agent has the same over the MCP bridge, and a
person under Helpers in the Workbench.

The role decides where a helper works: a `coder` in a private copy of the
folder, a `verifier` in the coordinator's folder itself, a `planner`,
`explorer`, `reviewer` or `researcher` in that folder without changing it, and
`gpu_ops` without a workspace. `workspace_mode` (`worktree`, `inherit`,
`read_only`, `none`) picks another where the role allows it.

| route | what it does |
|---|---|
| `POST /harness/sessions/{id}/subagents` | starts a helper of this session |
| `GET /harness/sessions/{id}/swarm` | the whole tree: each helper's status, tokens, and how many files its copy changed since its work was last merged (`unmerged_files`; `null` with `diff_error` when the copy cannot be read) |
| `POST /harness/subagents/{id}/integrate` | merges a helper's work into its coordinator's folder |
| `POST /harness/subagents/{id}/cancel` | stops a helper and the ones it started, and deletes their copies (`"cleanup_worktree": false` keeps them) |

**A copy of the folder as it is now.** A private copy is a git worktree in
Manifold's own data folder (under `/workspace/ephemeral` on a GPU instance).
It holds the coordinator's folder as it is at that moment, with work that is
not committed and files git does not track yet. Files git ignores (a `.venv`,
`node_modules`) are not in it. Nor are nested repositories, files too large
to checkpoint and files your user may not read; the answer lists those as `not_copied`. Making a copy runs no
hook and no filter of the repository, and commits, stages and changes nothing
in the folder. No copy can be made when the session's folder is not the top
level of a git repository: the helper is refused, with the reason.

**Merging.** A merge compares three versions of each file: the one the copy
started from, the helper's, and the folder's now. Files only the helper
changed are written exactly, byte for byte. When both changed the same text
file in different places, both edits are kept. Anything else is a conflict,
and then no file is changed at all: the answer (HTTP 409) names each file,
why, and the helper's side as a diff. Nothing is committed or staged, and your
branch, index and stash are never touched. A safety checkpoint is saved first,
so a merge is undone like any other change: roll back to the checkpoint its
answer names. From then on that work counts as not merged again, so it can
still be merged later and is not lost with the copy.

A merge does not wait for the coordinator to be at rest. It writes only files
that are still as they were when it looked, and it is never cut in half: like
a rollback, it finishes when the request that asked for it goes away, and
another merge or a rollback of the same folder waits its turn. Merging again
later brings only what the helper did since.

When you ask to approve file writes (`file_write` in `harness.gated_classes`),
a merge the model asks for shows its diff in Approvals first, and exactly what
the card showed is merged, whatever the helper does meanwhile.

**Ending a helper.** Cancelling one, or deleting its copy in the Workbench,
first saves what was never merged as a commit in your repository, under
`refs/manifold/worktrees/<helper>/discarded`; the answer gives its id
(`saved_commit`, for `git show`). When that is not possible the copy is kept
and the answer says why. The copy of a finished helper stays until then.

**Limits.** `swarm.max_concurrent_subagents` counts every helper that runs or
is being started, however many are asked for at once. `token_budget` and
`spend_limit_usd` cover a session together with all its helpers: a helper gets
what is left, and stops when the coordinator's limit is used up, with
`last_error` saying whose limit it was. `tokens_used_with_helpers` in the
session's view is the total.

What a coordinator is told about a helper's checks is what still holds: a
check that passed counts only until files may have changed after it.

## Another model for a session

A session is not bound to the model that it began with. While it is at rest,
give it another one: **Change model** above the conversation in the Workbench,
`/use <model>` in `manifold-agent` (or `--resume <session> --model <model>`),
`harness_set_model` for an agent, or `PUT /harness/sessions/{id}/model`. It then
goes on with a message, or with Resume when it is paused or failed. That is the
way on when the machine that served its model has been ended, when the
conversation no longer fits what the model reads, or when the work turns out too
hard for it.

The conversation, the folder, the tools, the checkpoints, the approvals and the
limits stay. What belongs to a model is asked anew: how many tokens it reads, and
whether it calls tools itself or writes them as text. When it reads less than the
conversation holds, the older part is summarized before its first answer. A
deeper model that becomes the session's own is taken off as the deeper one.

The new model has to be there: one that cannot answer now is refused, and the
session stays as it was. A helper keeps the model that its session chose. A
session's record says after which step the model changed, and each reply in it
which model wrote it.

## A deeper model for one turn

A session can work on a small model and give single hard turns to a larger one. Name it when you start the session ("Deeper
model" in the Workbench, `model_tier_policy.deep_model` in the API). A turn goes there when

- you ask for it: press **Use the deeper model for the next turn**, or `/model <name>` in `manifold-agent`,
- the model asks for it with its `escalate_turn` tool,
- `verify_workspace` failed `auto_escalate_after_failures` times in a row (2 unless you say otherwise, 0 switches it off).

The turn after that is on the small model again. `max_escalations` (5) limits how often, and `require_approval` makes the
tool ask you each time.

The larger model does not have to be there yet: its machine may be launched later. When it gives no answer, the session goes
on with its own model and is told why. Signed-in programs (`cli:...`) cannot take a turn, and a paid API only through an
alias that allows it.

## Comparing models

`POST /harness/evals` (Compare models in the Workbench, or `run_model_shootout`
over MCP; admins only) gives several models the same tasks and scores them.
Each run is a session on its own copy of the folder.

- **One start for all.** The folder as it is when the comparison starts,
  work that is not committed included, becomes one commit (`base_commit`) and
  every run starts from it; `not_copied` lists what it does not hold. A task
  may name another commit instead. A folder that is not the top level of a
  git repository, and a commit that does not exist, are refused at the start.
- **The check runs twice.** A task's `verification_command` runs once before
  any model worked (`baselines`) and once after each run. One that passes
  both times proves nothing: it is counted in `already_passing_count`, not in
  the pass rate, and is no example to train on. Its output is kept
  (`check_output`, the last 4,000 characters). It runs where the session's own
  commands would, and ends at `harness.shell_timeout_seconds` with everything
  it started. One that never finishes gives no verdict, unless it did finish
  before the model's changes: then the model broke it.
- **Only work is graded.** A model that never answered is `failed` with the
  reason and has no score. One that ran out of steps, or got stuck, is
  `failed` too, but what it left is still checked.
- **A LoRA adapter is really asked.** A candidate's `lora_name` is the model
  the gateway is asked for; when nothing serves it, the run fails and says so.
- **Cost** is the time each run took on the instance that served it, at that
  instance's price. It is 0 for a model on this computer, and `null`, never 0,
  when no price is known: an API, or an instance whose price is unknown. With
  `budget_usd_cap` such a candidate is refused at the start, because the cap
  could not be kept. When the cap is reached the current run is stopped and
  the rest are skipped.
- **No shell.** The models in a comparison have no `run_shell`, because nobody
  is there to approve its commands. Classes you gate in
  `harness.gated_classes` still ask.
- **Stopping.** Cancelling stops the model, a check that is running and
  everything it started. After a crash or a quit in the middle, the
  comparison is `failed` and says so, and its copies are deleted at the next
  start.

One small ref per comparison, `refs/manifold/worktrees/<id>/base`, stays in
the repository, so that the commit its results name can still be looked at.

## Budgets and limits

Both limits can be given at the start (in the Workbench's form, or with
`manifold-agent --token-limit N --gpu-limit USD`) and changed at any time.

- `token_budget`: counts prompt plus completion tokens as the model server
  reports them, for every model call the session and its helpers make (the
  summarizer's included). When a server does not report usage, or reports a
  count that is not a whole number from 0 to 2^63-1 (or a prompt count of 0, which no
  request has, or a completion count of 0 for a reply that holds text,
  reasoning or a tool call: a server that sends 0 there did not count; the
  summarizer's completion count of 0 is never believed), or a reply is cut short
  by an interrupt (a summarizer request interrupted before its answer came
  counts its prompt), or a request fails after the model server began
  answering (a stream error, or a connection lost mid-reply, including
  attempts that are retried), an estimate of its prompt and of everything
  the reply carried (text, reasoning and every tool-call argument,
  including those of a call that was not finished or was dropped; for the
  summarizer, which is not streamed, its whole message) is added and
  `tokens_estimated` turns true. A request the server refused before
  answering is not counted. Neither is a summarizer request that fails: it
  is not streamed, so nothing shows the server began answering it. A retry checks the
  budget before it is sent.
- A model that gives no answer is asked again. When it cannot be reached, or says that
  it is busy or still loading, the session waits for up to ten minutes; when a reply
  broke off or the server had an error, it asks three more times. Each time there is a
  `model_retry` event with the reason. Only then is the session `failed`. A refusal,
  such as a wrong key, ends it at once.
- When the GPU instance of a session does not answer, the session waits for it before
  its next tool call, up to ten minutes, with a `machine_waiting` event. After that the
  tools say that it is not connected. A command that ran when the connection broke is
  reported as unknown, and is not sent again.
- `manifold_ops` `launch_gpu` launches exactly the instance type the model
  asked for, the one its approval card names. `launch.fallback_instance_types`
  in `config.yaml` is never used for a launch of a session or of Autopilot: when the type has
  no capacity the launch fails, and the model can ask for another type,
  which gets its own approval card.
- `spend_limit_usd`: counts the dollars accrued by instances this session
  and its helpers launched through `manifold_ops` (their purpose starts with
  `harness:<session id>`), computed exactly as the Spend page computes them.
  The check uses the upper bound; when an instance's rate is unknown, the
  session refuses further launches because its spend cannot be bounded.
  Model API token costs are not counted: Manifold has no prices for them.
- `harness.max_steps_per_run` (100): model calls per run before it pauses.
- Read-only tool calls the model makes together run in parallel, at most 8
  at a time. Each result is saved (spilled when large) as soon as its call
  ends, so at most 8 full outputs are held at once; results always come
  back in the order of the calls. If one of them fails inside Manifold, the
  others are stopped and waited for before the run ends; no call outlives
  its run, and a call that finished keeps its real result.
- One reply runs at most 128 tool calls. Every call past the 128th is
  answered "not run" with the limit (`ok` false, `meta.data.tool_call_limit`),
  in call order, and is never prepared or started.
- An error result longer than 8,192 characters (one that quotes a very long
  path, tool name or argument the model sent) keeps its first and last
  4,096 characters around a note saying how many are not shown.
- A tool call's arguments larger than the spill threshold
  (`harness.spill_threshold_bytes` / `spill_threshold_tokens`) are shown to
  the model in later requests as a shortened copy: long string values are
  cut to 2,000 characters (200 when that is still too large) with a note;
  when even that is too large, or the arguments are not a JSON object, one
  note replaces them all. The call itself is handled with the full value
  (its result says what happened), and the turn keeps it in
  `meta.original_arguments`. Arguments that hold NaN, Infinity or a number
  too large for a float (`1e999`), an integer of more than 308 digits, or
  values nested more than 64 levels deep are invalid arguments: the call
  gets an error result saying which, and does not run. Text that is not
  valid JSON is always reported as not valid JSON, whatever it holds; only
  JSON's own whitespace (space, tab, CR, LF) may surround the value, so a
  block or argument text with a no-break space or form feed next to it is
  not valid JSON, in fallback mode as in native mode; valid
  JSON that is not one object is reported as such. Text nested so deep
  (about a thousand levels) that it cannot be read to the end is refused,
  and the reason says whether it is valid JSON is not known.
- In either tool mode, when the gateway takes no tool call from a reply that
  has a `<tool_call>` outside a fenced code block (or, in fallback mode, cut at its token
  limit, ends partway through writing such a tag), the model is always told
  why, then asked again (at most twice in a row; the third such reply
  pauses the session with `tool_call_not_run`). The message also says
  that none of that reply's tool calls was run, so a complete call before
  the one that was wrong is never taken to have run. A block runs from
  `<tool_call>` to the next `</tool_call>`, as the gateway reads it, so a
  `<tool_call>` shown in a code block and not closed there runs on past the
  code block, and a call written after it is read as part of it; the model
  is told so. A reply cut at its token limit is told its call was cut off
  only when a block really never closed; when every block in it was a
  complete, valid call, the model is told that the reply reached its token
  limit, so its calls were not run, and to write them again. In fallback
  mode, a reply cut at its token limit partway through what may be the
  opening tag of a call
  (it ends in `<`, `<tool_c` and so on, where the gateway would have read
  the start of a call: outside a code block, at the start of its line or
  right after a call) is told it was cut off just as it may have been
  starting a tool call, quoting the ending, since it may also be other
  markup such as `<br>`. A `<` after other text on its line, or inside a
  code block, is just text. A block inside a code fence is not judged by
  these rules (see "Tool calls written as text" above), and a
  wrong block (an unknown tool, for example) is named for what is wrong
  with it. Two calls on one line are accepted, as the gateway accepts them.
  A code fence inside a call's own body (a ```json block in a
  `<tool_call>`, which the gateway accepts) does not make later blocks
  count as fenced while the gateway holds that call: it does not read a
  held call for fences (text written after the call releases it, and its
  body is then read like any other text). If no specific cause can be found, the model is told that no
  call could be taken and is given the format again, never nothing. In
  native mode the model is told what happened without being taught the
  text format or its rules: when the reply was cut off at a token limit,
  that it was cut off there (with the limit the model server received) and
  that none of its tool calls was run, so it can send them again with
  smaller arguments; otherwise, that its reply contains `<tool_call>` text
  from which no call was taken, and to call tools with its tool-calling
  interface. In native mode a reply cut at its token limit whose only sign
  of a call is such a partial opening tag (no `<tool_call>` outside a code
  block, no dropped call) is a text answer and gets no repair. When a reply is cut off at a token limit inside its last tool
  call (a structured call whose arguments are not complete), that call is
  dropped and none of the reply's calls is run: each call it holds is
  answered "not run" with the reason and the limit the server received.
  Nothing from such a reply changes the workspace. A native reply that
  reaches its token limit after its tool calls are complete runs them.
  Tool calls written as text in a reply cut at its token limit are never
  run, in either mode; when no call was taken from that reply the model is
  told so, but when the same reply also made complete structured calls,
  those run and the text calls are dropped without a note.
- Each completed assistant turn records in `meta.max_tokens` the output limit the
  model server received for that reply; when the gateway lowered the
  requested limit to fit the server's context window, the requested one is
  kept in `meta.requested_max_tokens`. An interrupted turn
  (`meta.interrupted: true`) carries neither field.
- A reply whose stream passes a bound fixed before reading starts (the
  larger of 1,000,000 characters and 512 characters per token of the
  request's max_tokens, and never more than 16,777,216 characters, the
  bound of max_tokens 32768; a server that keeps to max_tokens never
  reaches it up to max_tokens 32768, and above that only after about
  65,000 tokens of an ordinary stream)
  is not read further: the stream is closed, the text read so far is kept
  as an assistant turn marked `meta.reply_size_limit` (also in its
  `assistant_turn` event) with no tool calls, its tokens are counted as an
  estimate, none of its tool calls run, and the run fails with the reason
  in `last_error`. A summary longer than its call's bound is a failed
  summary, and the deterministic digest is used.
- Tool output larger than `harness.spill_threshold_bytes` (16 KB) or
  `spill_threshold_tokens` is saved to a scratch file next to the database
  (`harness-scratch/<session>/`); the model sees the first and last lines
  and reads the rest with `read_file` on the `@scratch/...` path it is
  given. Lines longer than 2,000 characters are split into 2,000-character
  lines in that file so `read_file` can show all of them; `read_file` reads
  at most the first 4 MB of a scratch file, and the pointer says so when the
  file is larger. If the scratch file cannot be written (a full disk, an
  unwritable data dir), the model sees the same first and last lines and a
  note that the rest was not saved and why; the call keeps its own result
  and the run goes on.
- Text that cannot be stored as UTF-8: a file name is listed the way git
  lists an unusual one, in double quotes with a line break written `\n`, a
  byte that is not UTF-8 written `\xNN`, a backslash doubled and a double quote written `\"`
  (`"caf\xe9.txt"`; a file really named `caf\xe9.txt` is listed
  `"caf\\xe9.txt"`), in reminders, `git_status` and `git_rollback` results,
  checkpoint file lists, rollback results, the compaction summary's "Files
  touched" list, `glob_files` listings, the file part of each `grep_search`
  match, every name in a `read_file`, `edit_file` or `write_file` result or
  error, diff headers (`--- "a/x\ny"`), and the files on an approval card,
  so two different names never look the same. In other text (a
  tool's output, a command on a card) such a byte is written `\xNN` with
  nothing else changed, so it can look like text that already held those
  characters; an approval card says so in `preview_notes` when that
  happened. A key of a JSON object (a usage object, a preview, tool data)
  that would then read the same as another key of that object is shown as
  `<key> (another key is shown the same: N)`, so no entry is lost. A model server's
  unpaired escape such as `\ud83d` becomes U+FFFD in replies, reasoning,
  summaries and error messages, and is shown as the escape `\ud83d` where
  it is quoted, such as a tool name, which is then an unknown tool. A
  tool-call id that is not printable ASCII of at most 256 characters is
  replaced by one Manifold makes (`meta.synthesized_ids`).
- When the conversation reaches `harness.compact_threshold` (78%) of the
  model's context window, older turns are summarized into one structured
  summary. What the model is about to answer (the newest user message and
  any steering after its last reply, or its last tool calls with their
  results) is always kept word for word; up to `harness.keep_recent_turns`
  newer turns are kept word for word as long as the system prompt, tools, a
  summary allowance and those turns fit in half the window. If what must be
  kept does not fit the window, the session pauses with `context_exhausted`
  rather than dropping it. When the model server answers that a request is
  too long, the session compacts and retries once, with the same checks as
  any request (token budget, fit, the status reminder); if there was
  nothing to summarize, or the retry is too long again, it pauses with
  `context_exhausted`. A summary counts against the token budget, which is
  checked again before the next request.
- The user's current request (every message of theirs since the model's
  last finished answer, steering included; Manifold's own notes, such as a
  rollback note, are not part of it) is also kept word for word,
  even many tool steps later: it is repeated right after the summary,
  behind a short note saying it is not a new message. It counts against
  the same half-window budget, ahead of older tool steps. It is summarized
  instead only when it does not fit next to what the model is about to
  answer (its oldest messages go first), or when keeping it would leave
  nothing else to summarize. Then the summarizer is told to copy every
  constraint word for word, and the mechanical digest keeps up to 4,000
  characters of the user's newest message (its start and its end) and says where
  it cut. The full history stays in the database.

## External MCP servers

A session can use tools from external MCP servers, named `mcp__<server>__<tool>`.
It gets the ones you pick when you start it: tick them in the Workbench's
new-session form, or use `manifold-agent --mcp NAME`, or `mcp_servers` in
`POST /harness/sessions` and the MCP tool `harness_start_session`.
They are configured in `mcp_servers.json` next to Manifold's database (the
repository root in development; the file name is `harness.mcp_servers_file`,
and an absolute path there is used as it is). A folder that holds that
file can never be a local workspace, since a model that could write it
would choose the program Manifold starts and approve its own tools: keep it
outside every folder you allowed (Settings, or `harness.local_roots`).
Start from [`mcp_servers.example.json`](../mcp_servers.example.json) (both
of its entries are disabled). A filled-in file looks like this:

```json
{"mcpServers": {
  "docs": {"url": "https://docs.example.invalid/mcp",
           "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"},
           "auto_approve": ["search"], "operators": true},
  "files": {"command": "/path/to/server", "args": ["--stdio"],
            "env": {"API_TOKEN": "${FILES_TOKEN}"}}
}}
```

| field | meaning |
|---|---|
| `command` + `args`, `env`, `cwd` | a server Manifold starts (stdio). It gets the `env` you list plus the MCP SDK's few default variables (such as `HOME` and `PATH`, to which Manifold adds the folders of Homebrew, npm, uv, nvm and other Node managers, so `npx` and `uvx` work), not the rest of Manifold's environment. `cwd` must be absolute; without it the server runs where Manifold does, and in the app in your home folder. Name the folder for a server that offers files |
| `url` + `headers` | a Streamable HTTP server that is open or takes a key; for one with a login see below. `https`, or plain `http` to localhost only; no credentials in the URL |
| `auto_approve` | tool names that run without asking. Every other tool asks (`external_mcp_write`), whatever the server says about itself. Read again before every call, so removing a tool takes effect at once. Editing it (or `operators`) does not reconnect the server, so calls running on it are not cut |
| `operators` | `true` lets operators give the server to a session and decide its cards; otherwise both need admin. Default `false` |
| `enabled` | `false` keeps the entry but never connects. Default `true` |
| `call_timeout_seconds` | per call, up to 3600. Default `harness.mcp_call_timeout_seconds` (60). For an HTTP server Manifold waits for the next bytes of an answer at least this long plus 30 seconds (and never less than 300), so a call always ends at its own timeout |
| `type` | optional: `stdio`, `http` or `streamable-http`, and it must agree with `command`/`url` |

Rules:

- A server name is lowercase letters, digits and `-`, up to 32 characters,
  starting with a letter or digit.
- Exactly one of `command` or `url`.
- `${VAR}` placeholders work in `env` and `headers` only and are read from
  the backend's environment when the server connects. A missing or empty
  variable makes that server invalid, and the error names the variable,
  never a value.
- Values are never shown, logged or stored: `GET /harness/mcp-servers`
  (admin) lists key names only.
- An unknown field makes the entry invalid, so a typo such as
  `autoApprove` is reported instead of silently ignored.
- A bad file never stops the backend; the list shows `config_error`. A file
  nested too deeply to read says so rather than calling it invalid JSON.
  While the file cannot be read, no new MCP call is made and no connection
  is closed: a call that is running finishes, and the servers stay as they
  were until the file reads again.
- A server that does not start mostly says why on its stderr: a key that is
  missing, a folder that is not there. `connect_error` quotes the end of it.
  The first start with `npx` or `uvx` downloads the server; when that takes
  longer than 30 seconds, connect once more.
- Manifold itself does not log in with a browser, and does not speak the
  older protocol of addresses that end in `/sse`. For both, let `mcp-remote`
  stand in between (it needs Node.js):

  ```json
  "notion": {"command": "npx",
             "args": ["-y", "mcp-remote", "https://mcp.notion.com/mcp"]}
  ```

  The first connection opens the login in your browser. When you need longer
  than 30 seconds for it, connect once more afterwards. The login is
  remembered in `~/.mcp-auth`, in plain files that only your user can read. A
  server that also takes a key (GitHub does) needs none of this: name the key
  under `headers`.
- `tools_tokens` is about how much a server's tools add to every request of
  a session that has it. Among well-known servers that is 600 tokens (time)
  to 20,000 (Notion), and a model with a small window has no room for the
  latter. Settings and the form for a new session show it.
- The file is read on every use, so an edit needs no restart.
  `GET /harness/mcp-servers` first pings every open connection:
  `connected` is true only when the server answered (an error answer, or
  an HTTP error status, counts as an answer, except 502, 503 and 504, which
  a gateway or proxy answers when it could not reach the server), false when it is not
  connected (a connection that had ended is closed, and `connect_error`
  says so: a stdio server whose process exited, or an HTTP server that
  answers 404 for the session id it gave the connection, because it
  restarted or the session expired; a 404 from a server that gave the
  connection no session id is an answer like any other HTTP error status),
  and null when that cannot be told: no answer within 5
  seconds (busy or stuck), a 502, 503 or 504 from a gateway in front of the
  server, or an error with code -32000, which the MCP
  library also uses to report a connection that closed. A ping never
  closes a connection, so calls running on it are not cut. `?refresh=true` also connects
  every server that is not connected, which starts its program and lists
  its tools. A server's tool list is read once per connection: a connected
  server shows the list it gave when it connected, and the list is read
  again only when Manifold reconnects (after what the connection is made
from is edited: `command`, `args`, `env`, `cwd`, `url`, `headers`, the
transport, or an HTTP server's `call_timeout_seconds`; after the
  connection ends, which Manifold notices before it uses the list or
  reports the server, or after a backend restart).
- A tool whose input schema holds NaN or Infinity, an integer of 309 to
  4,300 digits, or is nested more than 64 levels deep (up to about 195), is
  not offered; `GET /harness/mcp-servers` lists it as skipped with the
  reason. An integer of more than 4,300 digits, or nesting deeper than
  about 195 levels, is refused earlier, by the MCP library's own JSON
  reader, which drops the whole message: a tool list
  holding one never arrives, so the server shows as not connecting (none of
  its tools is offered), and a call result holding one is reported as a
  timeout whose outcome is unknown. A call whose arguments cannot be written as a
  request (text that is not valid Unicode) is refused without being sent,
  and without asking for approval first. When an HTTP server answers a
  call with 404 for the session id it gave the connection (it restarted, or
  the session expired), it did not process the call: Manifold reconnects
  once and sends it once more, and if that is refused too the result says
  the tool did not run. A server that gave the connection no session id (a
  stateless server) may answer 404 after running the tool, so that call is
  not sent again and its outcome is reported as unknown. A call answered with error code -32000 is reported as
  outcome unknown, because the MCP library uses the same code for a
  connection that closed; the connection is kept, so other calls on it are
  not cut. Manifold does not check a call's result against the output
  schema a server lists for the tool; the result reaches the model as the
  server sent it. (The MCP library's check would fetch any `$ref` in that
  schema, `file://` URLs included, synchronously and with no timeout, so a
  server could make the backend read a local file or stop responding.)
- A session's MCP tools are fixed when it is created. A call goes to the
  tool the session froze, by the server's own name for it: a tool the
  server adds later under the same sanitized name (for example `fs_read`
  next to `fs.read`) is never called in its place, and the approval card
  and audit row name the tool that runs. A server that changes its tools
  later does not change a running session; calling a tool the server no
  longer has is an error the model sees. The server's own names are kept
  in memory only: after a backend restart, or in a fork, a tool is matched
  again from the server's listing only when that listing is complete and
  exactly one listed tool has its sanitized name, and the server can offer
  it. When two do, when the server cannot be listed when the run starts,
  when its listing was cut short (a repeated pagination cursor, or more
  than 100 pages), or when it still lists the tool but its current schema
  cannot be offered, calls to that tool are refused with that reason
  (nothing is sent) until a later run can match it. A listing that was cut
  short stays cut until Manifold reconnects to that server, since the list
  is read once per connection. Without a restart, a
  call to a tool missing from a listing that was cut short is refused with
  "whether the server still offers it cannot be told", not as a removal.
- Edits to `mcp_servers.json` apply at once, to existing sessions too. A
  server that is disabled, removed, made invalid, or closed to operators
  (for an operator's request, or a run an operator started) is refused at
  the session's next message, resume, fork, run start or call to that
  server, and a run in progress pauses with `access_revoked`. A revoked
  MCP server does not block a rollback, which touches only the workspace.
- The allowed folders and `harness.local_sandbox` hold for existing local
  sessions the same way: they are checked at the next message, resume,
  fork, rollback, run start and tool call that touches the workspace. A
  folder added or removed in the app counts at once; config.yaml is read
  when the backend starts, so a change there applies after a restart.

## From an agent: the MCP bridge

Agents connected to Manifold's MCP server (see
[manifold-skill.md](manifold-skill.md)) have `harness_start_session`,
`harness_list_sessions`, `harness_get_session`, `harness_send_message`,
`harness_wait_events` (called with `next_after` until it says `done`; when
the session is not running, `next_step` says what to do),
`harness_interrupt`, `harness_resume`, `harness_set_model`, `harness_fork`,
`harness_rollback` and
`harness_list_mcp_servers`. Approvals use the existing
`get_pending_approvals` and `decide_approval`. Each bridge call is audited
(actor `mcp`); for a `local` session the row keeps only the workspace kind
or the session id (and the call's `note`), and a refusal is recorded
without its text, which can name the folder.

The bridge keeps its answers short. `harness_wait_events` waits up to 50
seconds, in Claude Code up to 25 minutes, and leaves out streamed text
(`live=true` adds it).
`harness_get_session` returns the newest 4 turns and says how many it left
out. In both, texts over 1,000 characters are cut and say so, except what the
model answered; `harness_get_session` with `turns_after` and `max_turns=1`
returns any turn whole. `list_agent_capsules` lists sealed sessions without
their turns, and `get_run_capsule` reads one.

## What is not done

- Tool calls have been tried with two small real models on a Mac
  (Qwen2.5-Coder 1.5B, which writes its calls as text, and Qwen3 1.7B, which
  makes them natively, both on llama.cpp), not with the larger models a GPU
  instance serves, and not with vLLM or SGLang.
- No real GPU instance's shell has been tested yet, only a local stand-in for
  SSH. Twelve well-known MCP servers were tried by hand (December 2026); the
  tests use small ones of their own. The Docker sandbox is tested against a real Docker
  on Linux, but not against Docker Desktop on a Mac.
- Local workspaces are not supported on Windows.
- Model API token costs are not counted toward `spend_limit_usd`.
- A checkpoint looks at every file of the folder that git does not ignore.
  A run on this computer reads each of them once, and again only after it
  changed: with 4,000 files that takes about 1.5 to 2.5 seconds the first time
  and 0.7 after that, for each step twice (measured on a busy Mac). On a GPU
  machine every file is read each time. A folder with far more files is slow
  to work in: put data and build results into `.gitignore`.
- A process that leaves a command's process session (`setsid`, a daemon)
  is reported when it still holds the output (`escaped`), never stopped;
  one that lets go of the output is not seen at all. A GPU box with neither
  procps `pgrep -s` nor `python3` reports every stop as unconfirmed.
- `jq` stays read-only, so a `jq` program that never ends or allocates
  without limit (`[range(1e10)]`) runs unasked until the timeout. Docker
  caps it at 4 GB; on this computer nothing caps its memory.
- Sessions created before the repository pin was stored (earlier builds
  of this phase) find their repository again after a restart.
- In Docker, container code can create a new `.git` in a writable folder of
  the workspace; Manifold does not check for one after a command.
- The one-container-per-workspace rule knows only this backend's
  containers: a second Manifold backend on the same machine (the dev server
  and the desktop app at once), or a container left by a crashed backend
  whose `docker kill` failed at restart, is not waited for.
- A host-sandbox command, Manifold's git, and glob/grep pass the workspace
  folder on by name: the folder is checked just before, so a folder swapped
  in that instant by another session's container is not caught (Docker
  mounts are, because no such container may run then).
