# The /v1 gateway: one address for every client

Manifold serves a model gateway at `http://localhost:8000/v1`. Point a
client at it and the client talks to a model running on one of your GPU
instances (or to a local engine on this computer). The gateway speaks the
three protocols agent tools use today, so nothing in front of it needs an
adapter:

| Protocol | Endpoint | Who speaks it |
| --- | --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` | the `openai` SDK, OpenClaw, most IDE assistants |
| Anthropic Messages | `POST /v1/messages`, `POST /v1/messages/count_tokens` | Claude Code, the `anthropic` SDK |
| OpenAI Responses | `POST /v1/responses` | Codex CLI, the OpenAI Agents SDK |
| Embeddings | `POST /v1/embeddings` | anything that embeds |
| Model list | `GET /v1/models` | all of the above |

Your model server (vLLM, SGLang, llama.cpp) only speaks chat completions.
The gateway translates the other protocols to and from it.

## How it works

1. Launch an instance and run a serving job on it (`vllm-serve`,
   `sglang-serve` or `llamacpp-serve`; the Jobs page, `deploy_model` over
   MCP, or `POST /models/deploy`). The server listens on the instance's
   loopback only.
2. Point your client at `http://localhost:8000/v1`. (When another program
   had port 8000 as the app started, Manifold is on the next free one. The
   bell says which, and **Connect Any Agent** on the Models page shows
   commands with it.)
3. The gateway resolves the request's `model` to a server, sends the
   request over the managed SSH connection, and streams the reply back in
   the protocol the client spoke.

The gateway adds **no listener** on any instance and, as shipped,
**launches nothing**. It only reaches models that are already running,
whose launch already cleared the budget and concurrency guards. It is a
router, not a spender. The one exception is opt-in and off by default:
an [autowake alias](#autowake-a-model-that-starts-its-own-gpu) can
launch the GPU you pinned for it, through those same guards.

Requests ride a pooled tunnel: the first request to a model server opens
one SSH port forward and one HTTP client, and every later request reuses
them. The tunnel closes when the SSH session it rides on ends (a dropped
link, a reconnect, a terminate) and reopens on the next request.

## Authentication

Every route accepts the credential in either header, because the two
client families disagree about where it goes:

- `Authorization: Bearer <key>` (OpenAI clients, current Anthropic SDKs,
  Claude Code with `ANTHROPIC_AUTH_TOKEN`)
- `x-api-key: <key>` (older Anthropic SDKs, Claude Code with
  `ANTHROPIC_API_KEY`)

The key is one of two values from Manifold's `.env`:

1. `MANIFOLD_PROXY_KEY`, if you set one: a key you can hand to model
   clients without giving them the rest of the Manifold API.
2. Otherwise `MANIFOLD_API_TOKEN`, the backend's own token, or any
   token that you made in Settings, API access. Such a token needs the
   **operator** role to generate (`chat/completions`, `messages`,
   `responses`, `embeddings`) and only **viewer** to list models or count
   tokens.

`.env` lives in the repo root in development and in the app's data folder
(for example `~/Library/Application Support/Manifold`) for the desktop
app. The gateway is open when neither value is set, and in mock mode
(`MANIFOLD_MOCK=1`), where the API token is not enforced anywhere. A
`MANIFOLD_PROXY_KEY` you set is enforced in every mode.

## Choosing a model

The `model` field is resolved in this order:

1. **An instance id** (`i-abc123`, or `i-abc123:8001` for one port) pins
   the request to that server.
2. **A name a server answers to.** The gateway reads each server's own
   model list, so this covers the base model, a `served_model_name`, and
   every LoRA adapter loaded on it. The id you deployed under works too.
3. **An alias** you configured (below).
4. **A local engine**: `local:ollama/<model>` or `local:lmstudio/<model>`.
5. **The only model there is.** When exactly one name is served anywhere,
   any `model` value routes to it. This is what lets the names that Claude
   Code and Codex ask for (`claude-sonnet-5-6`, say) land on your one local
   model with no configuration.

With two or more different names served, an unknown name is a `404` that
lists what is available. The gateway never guesses between models. While a
server is still loading and has not listed its models, an unknown name is
a `503` ("cannot tell yet") instead, because it may be a name on exactly
that server.

When nothing is served at all, the answer is a `503` as long as a GPU
machine is on or starting, and a `404` when there is none: asking again
would not help. `/v1/messages` answers `400` where the others say `404`,
because Claude Code shows the text of a `400` and replaces that of a `404`.

### LoRA adapters

An adapter is a model name of its own. Ask for it by name and the request
runs on the adapter; ask for the base model and it runs on the base.

Load one on a running server (started with `enable_lora` set), without
restarting it:

```bash
curl -X POST http://localhost:8000/instances/<instance-id>/loras/load \
  -H "Authorization: Bearer $MANIFOLD_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "coder", "lora_path": "/data/outputs/coder-v1"}'
```

`lora_path` is a path on the instance and must be inside `/data/outputs/`
(where `axolotl-finetune` writes adapters) or `/data/models/`. Anything
else is refused before it reaches the server. `lora_name` is 1 to 64
characters from letters, digits, `.`, `_` and `-`, and must not already
mean something to the gateway: an instance id, a model name on another
server, or an alias (`409`). Unload with
`POST /instances/<id>/loras/unload` and `{"lora_name": "coder"}`. Over
MCP the tools are `load_lora_adapter` and `unload_lora_adapter`.

A running server does not notice that an adapter was trained again: unload
it, then load it under the same name.

llama.cpp servers cannot load an adapter while running.

### Aliases

An alias is a name clients may ask for, mapped to an ordered list of
targets. The first target that is usable answers; the next one is the
fallback when it is not.

```bash
curl -X PATCH http://localhost:8000/gateway/aliases \
  -H "Authorization: Bearer $MANIFOLD_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"aliases": {
        "manifold/coder": {"targets": ["coder", "Qwen/Qwen3.5-4B",
                                       "local:ollama/qwen3:8b"]},
        "claude-sonnet-5-6": {"targets": ["Qwen/Qwen3.5-4B"]}
      }}'
```

`PATCH` changes the aliases it names and keeps the others; `"name": null`
takes one away. `PUT` replaces the whole list. The same is under Settings,
Names for models.

A target is a served model name, a `local:` engine, or `api:<name>` for a
frontier API configured under `hub.api_brains`.

**A paid API is never a silent fallback.** An alias that lists an `api:`
target must also set `"allow_paid": true`, or the save is refused. The
switch under a saved key (Settings, Keys for models) makes such an alias.
`api:<name>` cannot be requested directly, and an unknown model name never
falls through to one. Such an alias has `"paid_api": true` in `GET /v1/models`,
and nothing picks it by itself while another model is ready: `manifold-agent`
wants it named with `--model`. Changing aliases needs the admin role and is
audited.

If something an alias points at is later removed (an API entry deleted
from `config.yaml`), that alias is listed under `invalid` in
`GET /gateway/aliases` with the reason, and requests for it are refused
with a `503` until it is fixed. The other aliases keep working.

Set `"include_local_engines": true` to list running local models in
`GET /v1/models`. They are routable by `local:` ref either way. When no
GPU instance serves anything and a request names something else, the
refusal lists the local refs that are answering, and `manifold-doctor`
lists them too.

### Autowake: a model that starts its own GPU

An autowake alias is a model name that costs nothing while nobody uses
it. The first chat request for it launches the GPU you pinned, starts
the model server on it, and tells the client to come back. When the
machine has been idle for its timeout, Manifold terminates it the way it
terminates any idle instance (files are rescued first) and the alias is
asleep again.

A request that can start a machine is a request that can spend money, so
this is **off by default** and stays inside every guard:

1. **Switch it on** in `config.yaml`, then restart Manifold. Only a
   YAML boolean that reads as true counts. Write `true`. YAML also reads
   an unquoted `yes` or `on` as true, so those switch it on too. A quoted
   string such as `"true"` or `"yes"` does not.

   ```yaml
   gateway:
     autowake_enabled: true
   ```

2. **Configure the alias.** Every launch field must be pinned. Nothing is
   filled in when it wakes, and a save with a field missing is refused.

   ```bash
   curl -X POST http://localhost:8000/gateway/autowake-aliases \
     -H "Authorization: Bearer $MANIFOLD_API_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"name": "manifold/coder",
          "model_id": "Qwen/Qwen3.5-4B",
          "provider": "lambda",
          "instance_type": "gpu_1x_a10",
          "region": "us-west-1",
          "max_active_seconds": 14400,
          "idle_timeout_seconds": 900}'
   ```

   Optional fields: `filesystem` (leave it out for scratch only),
   `max_lifetime_seconds`, `require_approval`, and `options` (the serving
   choices `POST /models/deploy` takes: `workload`, `target_context`,
   `engine_preference`, `quant_preference`, `prefix_caching`,
   `max_num_seqs`, `enable_lora`). Saving needs the operator role, is
   audited, and launches nothing.

3. **Ask for it** like any model: `"model": "manifold/coder"`.

What a wake goes through, in order:

- **The planner**, exactly as `POST /models/deploy` runs it. A model that
  does not fit the pinned machine is refused.
- **`policy.yaml`, the hourly spend limit and the concurrency limit**, in
  the same launch guard as every other launch. The launch is judged under
  the limits of whoever saved the alias, and it uses the pinned instance
  type only (never a fallback type). The planner's own policy check uses
  the same person's role, so who sent the request never changes the
  answer.
- **The approval gate.** If launches need approval (Settings, on by
  default) or the alias sets `"require_approval": true`, the wake stops at
  an approval card. Nothing is launched until somebody approves it, and it
  is denied if nobody answers in time.

While the alias is waking, every request gets HTTP `503` with
`Retry-After: 30` and a status inside the error object, in the envelope
of the protocol the client spoke:

```json
{"error": {"type": "api_error", "code": "model_waking",
           "message": "Model alias 'manifold/coder' is waking ...",
           "autowake": {"alias": "manifold/coder", "state": "waking",
                        "stage": "provisioning", "instance_id": null,
                        "eta_note": "The GPU instance is being launched ..."}}}
```

`stage` is `awaiting_approval`, `provisioning` or `loading_model`.
`instance_id` is `null` until the cloud has named the instance.
`eta_note` says what the wait depends on. Manifold does not estimate it.
However many requests arrive, one launch is made.

If the wake is refused, the `503` carries the guard's own reason
(`code: autowake_refused`), nothing is launched, and the alias answers
with that same refusal for `autowake_refusal_cooldown_seconds` (300 by
default) before another request may try. `Retry-After` is sent only for
refusals that can clear on their own, such as the spend limit or a cloud
whose catalog could not be read (`refusal_code: provider`).

Good to know:

- With `autowake_enabled: false`, a request for a sleeping alias gets a
  `503` that says autowake is disabled. Nothing wakes.
- Only `/v1/chat/completions`, `/v1/messages` and `/v1/responses` wake an
  alias. Embeddings, token counting and `GET /v1/models` never do.
- If the pinned model is already being served, the alias uses that server
  and launches nothing.
- Set `autowake_wait_seconds` (at most 45) to hold a request open while
  the model finishes loading, so the client's first retry is not needed.
  A request is never held through a boot.
- `GET /gateway/autowake-aliases` lists each alias with its state
  (`sleeping`, `waking`, `awake`) and its last refusal. `DELETE
  /gateway/autowake-aliases/<name>` removes one. A machine it already
  woke is not terminated by the delete. It stays an ordinary instance
  with the same idle timeout.
- After two wakes in a row that started a machine on which the model did not
  work (the server crashed, or the machine never got ready), requests wake the
  alias no more. It answers `refusal_code: gave_up` with the last reason, and
  the bell says so. Without this, a model that crashes at every start would
  keep paying for one machine after another as long as a client asks. When the
  cause is mended, press **Let it wake again** under Settings, or save the
  alias again. A wake whose model answered for at least its idle timeout
  starts the count again.
- If a wake's launch fails but its machine may still be running (a boot
  that timed out, for example), the alias does not launch another one.
  It answers `refusal_code: launch_failed_instance_up`, names the
  instance, and wakes again only once Manifold sees that machine gone.
  Terminate it yourself if you do not want it.
- If the create call itself got no answer (it timed out, or the cloud
  failed in the middle of it), nobody knows whether a machine was
  started. The alias answers `refusal_code: launch_outcome_unknown` and
  launches nothing. Manifold looks for the machine in the cloud's own
  listing: if it is there, it becomes that launch's machine and is
  stopped when idle like any other; if nothing has appeared after five
  minutes, the alias can wake again.
- A client that gives up after the first `503` still leaves a machine
  coming up. It serves nobody, goes idle, and is terminated after
  `idle_timeout_seconds`. That is the most one abandoned wake costs.

## Claude Code

```bash
export ANTHROPIC_BASE_URL=http://localhost:8000
export ANTHROPIC_AUTH_TOKEN=<MANIFOLD_PROXY_KEY or MANIFOLD_API_TOKEN>
export ANTHROPIC_MODEL=Qwen/Qwen3.5-4B
export ANTHROPIC_DEFAULT_HAIKU_MODEL=$ANTHROPIC_MODEL   # its side jobs
export ANTHROPIC_DEFAULT_SONNET_MODEL=$ANTHROPIC_MODEL  # and its helpers
export ANTHROPIC_DEFAULT_OPUS_MODEL=$ANTHROPIC_MODEL
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=40960             # the model's window
claude
```

Claude Code takes a model that it does not know for one with 1M tokens.
**Connect Any Agent** on the Models page fills all of this in, for the other
programs too.

What the gateway does for it:

- Translates the request: system blocks, text and image content,
  `tool_use` and `tool_result` blocks, tools, `tool_choice`,
  `stop_sequences` and `thinking`. `cache_control` markers are dropped
  (a local server caches prompt prefixes on its own), and the translation
  is deterministic, so the prefix a server has cached stays valid from one
  turn to the next.
- Translates the reply: reasoning becomes `thinking` blocks, tool calls
  become `tool_use` blocks, and usage reports `cache_read_input_tokens`
  when the server reports cached tokens.
- Answers `count_tokens` with the model server's own tokenizer when it has
  one, otherwise with an estimate. The `X-Manifold-Token-Count` response
  header says which (`tokenizer` or `estimate`).
- Rewords a context overflow to `prompt is too long`, the phrase Claude
  Code looks for to compact the conversation and continue.
- Fits `max_tokens` to the model. Claude Code asks for up to 32,000 output
  tokens, and a model server refuses any request whose prompt plus
  `max_tokens` exceeds its context window. When the prompt itself fits,
  the gateway retries once with the room that is left and reports it in
  the `X-Manifold-Max-Tokens` response header. (The same applies to the
  other protocols.)
- Passes `output_config.format` (a JSON schema) to the model server as
  structured output.

Limits worth knowing: server-side tools (web search, code execution) are
not offered to a local model and are named in the
`X-Manifold-Dropped-Tools` response header; PDF documents are refused;
`thinking.budget_tokens` is not enforced, because local engines have no
thinking budget.

## Codex CLI

In `~/.codex/config.toml`:

```toml
model = "Qwen/Qwen3.5-4B"
model_provider = "manifold"

[model_providers.manifold]
name = "Manifold"
base_url = "http://localhost:8000/v1"
env_key = "MANIFOLD_API_TOKEN"
wire_api = "responses"
```

These lines have to stand above everything else in the file. For one session
without changing it, give the same as options, as **Connect Any Agent** does:

```bash
codex -c model_provider=manifold -c 'model_providers.manifold={name="Manifold", base_url="http://localhost:8000/v1", env_key="MANIFOLD_API_TOKEN", wire_api="responses"}' -m Qwen/Qwen3.5-4B
```

`OPENAI_BASE_URL` alone does nothing: Codex 0.180 does not read it and sends
the conversation to OpenAI.

The gateway emits the Responses event stream Codex consumes
(`response.created`, `response.output_item.added`, text and
function-argument deltas, `response.output_item.done` with each complete
item, then `response.completed`). Function tools work, including the MCP
tools Codex groups under `namespace` entries. Built-in tools such as
`web_search` are dropped and named in `X-Manifold-Dropped-Tools`.

`previous_response_id` is supported: the gateway keeps each response's
conversation for 24 hours (`gateway.response_ttl_hours`), readable only by
the credential that created it. Send `"store": false` to keep nothing.
As with OpenAI, `instructions` are not inherited by the next response;
system and developer messages sent in `input` are. A conversation larger
than `gateway.response_max_bytes` is not kept, and the response says so
(`"store": false`).

## OpenCode

It knows a server as a provider with its models. In `opencode.json`, in the
project or in `~/.config/opencode/`:

```json
{
  "model": "manifold/Qwen/Qwen3.5-4B",
  "provider": {
    "manifold": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Manifold",
      "options": {
        "baseURL": "http://localhost:8000/v1",
        "apiKey": "{env:MANIFOLD_API_TOKEN}"
      },
      "models": {
        "Qwen/Qwen3.5-4B": { "name": "Qwen/Qwen3.5-4B" }
      }
    }
  }
}
```

## Cursor

Cursor cannot use a model behind Manifold. It sends every request through its
own servers, and those cannot reach an address on your computer. It can use
Manifold's tools over MCP ([mcp-setup.md](mcp-setup.md)).

## The openai SDK

```python
from openai import OpenAI

# api_key: MANIFOLD_PROXY_KEY if you set one, else MANIFOLD_API_TOKEN
# (both live in Manifold's .env). Any value works in mock mode.
client = OpenAI(base_url="http://localhost:8000/v1", api_key="<from .env>")

print([m.id for m in client.models.list().data])

reply = client.chat.completions.create(
    model="Qwen/Qwen3.5-4B",
    messages=[{"role": "user", "content": "Explain LoRA in one sentence."}],
)
print(reply.choices[0].message.content)

vectors = client.embeddings.create(model="BAAI/bge-m3", input=["hello"])
```

Every standard parameter is passed through to the model server.

## Models that agents cannot use

A model calls a tool only when it knows that there is one. Some chat templates
never show it the tools of a request: DeepSeek R1 Distill, Phi-4, Gemma 3 and
Qwen2.5-VL are among them. Claude Code and Codex then get text and nothing
happens. The deploy plan says so before you pay for a machine (`sees_tools`
in its `recipe`). An agent session in Manifold still works with such a model:
it asks the server when it starts, and has the model write its calls as text.

## Reliability middleware

Local models get agent protocols slightly wrong in a few predictable
ways. The gateway corrects only what it can correct without guessing:

- **Inline reasoning.** A reply that begins with `<think>...</think>` has
  that part moved to the protocol's reasoning field (`reasoning_content`,
  a `thinking` block, or a reasoning item).
- **Tool-call syntax.** Arguments wrapped in a markdown code fence, with a
  trailing comma, in doubled braces (`{{...}}`, which Qwen2.5-Coder's own
  chat template shows), or double-encoded as a string are parsed into the
  JSON they plainly are.
- **System messages in the middle.** Claude Code and Codex send some while a
  conversation goes on. Qwen3.6 and 3.8 refuse such a request, and gpt-oss and
  MiniMax leave the message out. The model gets it inside the user's turn, at
  the same place, between `<system_message>` tags. A frontier API gets the
  conversation unchanged.
- **Empty replies.** An earlier reply of the model without text and without a
  tool call becomes `(no answer)`. Ministral 3 refuses every request that
  still has an empty one in it.
- **Conversations that a model's chat template refuses.** Llama 3 does not take
  two tool calls in one reply, Gemma 2 has no system role, and Gemma 3 refuses
  two user messages behind each other. When a server says so, the gateway
  changes the form of the conversation and sends it again. Nothing is left out,
  and other models get it as it was. `X-Manifold-Raw: 1` turns this off, like
  the two rules before it.
- **Leaked tool calls.** A `<tool_call>{...}</tool_call>` left in the text
  becomes a real tool call only when it is complete, names a tool the
  request declared, carries every field that tool's schema requires,
  starts its own line outside any code block, and ends the reply. A call
  the model is only quoting or explaining stays text.

It never invents a call, never fills in a missing required field, never
hands out a call the model did not finish (one cut off by the token limit
is dropped), and never changes arguments beyond syntax. Arguments that still do not parse
are passed on as the model wrote them (Chat, Responses) or reported as an
error (Anthropic, where an input must be an object). Every repair is
counted in the request log.

Send `X-Manifold-Raw: 1` to turn the middleware off for a request. It is
also off for requests it does not understand: `n` greater than 1, and
`logprobs`.

## Several servers for one model

When two or more servers answer to the same name, the gateway keeps each
conversation on one of them, because a server reuses the cache of a prompt
prefix it has already seen. The session key is the client's own cache key
when it sends one, otherwise the system prompt, tool names and first user
message.

A session moves to another replica only when its own replica reports that
it is saturated (requests waiting, or the KV cache nearly full) **and**
another replica is known to be in better shape. Load comes from each
server's `/metrics` page, read at most every 5 seconds. A replica whose
metrics cannot be read is never assumed idle. If the chosen replica is
unreachable (its server is down), or answers that it cannot take the
request now, the next one is tried. A request that was sent and then timed
out or lost its connection is not replayed elsewhere: it may have run.

## What happened: `GET /gateway/metrics`

One row per request: protocol, requested and resolved model, instance,
caller, status, prompt, cached and completion tokens, time to first token,
total time, tokens per second, tool calls and tool repairs. Plus totals
per protocol and model, and each replica's last-read load with its age.
Over MCP: `get_gateway_metrics`. `protocol` and `since` filter both the
rows and the totals.

A failed request carries an `error_code` and a sentence in `error`. A
model server's own error text is returned to the client that made the
request and is not stored, because it can quote the request back. Viewers
see `error_code` only.

A `null` means "not measured", never zero. A request that was not streamed
has no time to first token and no tokens per second. A server that reports
no usage has no token counts. vLLM reports cached tokens only when started
with `--enable-prompt-tokens-details`, and SGLang with
`--enable-cache-report`; the bundled templates pass both.

## Notes and limits

- **Cost is the instance, not the request.** You pay for the GPU by the
  hour while the serving job runs. Using a model counts as activity, so an
  instance is not idle-terminated mid-conversation. Terminate it when you
  are done.
- **Errors** come back in the envelope of the protocol you spoke. A model
  that is still loading is a `503` with `Retry-After`.
- **Legacy completions** (`/v1/completions`) are not served.
- **Embeddings** need a server that serves them. A chat server does not.
  Deploy an embedding model such as `BAAI/bge-m3` like any other: Manifold
  sees what it is and starts vLLM, or llama.cpp for a GGUF file, the way
  such a model needs it. If you queue `llamacpp-serve` yourself, set
  `embeddings` to true. A local engine works too. Rerankers and classifiers
  are not passed on by the gateway.
