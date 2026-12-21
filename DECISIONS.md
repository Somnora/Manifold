# Decisions

A running log of non-obvious architectural and implementation choices: what
was decided, what the alternatives were, and why. Written for someone
learning backend development. Newest entries at the bottom.

---

## 2026-07-10 — Verify the Lambda API from its OpenAPI spec, not blog posts

**Decided:** Implement `RealLambdaClient` against the machine-readable spec at
`https://cloud.lambda.ai/api/v1/openapi.json` (v1.10.0), and record the facts
we depend on in `lambda_api.py`'s docstring.

**Alternatives:** Trust tutorials/HOWTOs, or the older
`cloud.lambdalabs.com` domain (it now 301-redirects; the spec marks it
deprecated).

**Why:** API details drift, and this project's error handling hangs on exact
strings — e.g. capacity failures are identified by the error code
`instance-operations/launch/insufficient-capacity` inside an
`{"error": {code, message, suggestion}}` envelope. Reading the source of
truth once beats debugging a mystery later. Lesson: when a vendor publishes
an OpenAPI spec, treat it as the contract.

## 2026-07-10 — Interfaces + injected dependencies at every external boundary

**Decided:** Three seams, each an abstract interface with a real and a mock
implementation: `LambdaClient` (Lambda API), `StorageClient` (S3 adapter),
and the `connect_fn` hook inside `ManagedConnection` (SSH dialing).
`create_app()` accepts any of them as arguments.

**Alternatives:** Call `httpx`/`boto3`/`asyncssh` directly where needed and
monkeypatch in tests; or use a mocking library like `responses`/`moto`.

**Why:** The project rule is "no live spend during development" — the whole
test suite and the dashboard must run against fakes. An explicit interface
makes the fake a first-class citizen (the mock dashboard mode uses the same
`MockLambdaClient` as the tests) instead of test-only patch magic. It also
documents exactly which slice of each vendor API we use.

## 2026-07-10 — Launch endpoint returns 202 immediately; the pipeline runs in the background

**Decided:** `POST /instances` does validation and guard checks synchronously
(so rejections are instant and explicit), then persists a `launches` row and
runs retry → boot-wait → SSH-connect as an `asyncio` background task. Clients
poll `GET /launches/{id}` to watch `launching → retrying → booting → active`
(or `failed`, with the error message preserved).

**Alternatives:** (a) Block the HTTP request until the instance is live —
but capacity retries plus booting can take many minutes, and browsers/proxies
time out. (b) A job queue like Celery/Redis — banned by the stack rules and
overkill for a single-user local tool.

**Why:** The status lives in SQLite, so retry progress survives page reloads
and is trivially renderable by the dashboard ("never fail silently"). This is
the standard "accepted for processing" pattern behind HTTP 202.

## 2026-07-10 — Guards compute against LIVE Lambda state, not our database

**Decided:** The concurrency and budget guards list instances from the Lambda
API at request time and sum `price_cents_per_hour` over everything still
billable (`booting`/`active`/`unhealthy`).

**Alternatives:** Track running instances in SQLite and check that.

**Why:** Our DB only knows about launches made through Manifold. If an
instance was launched from Lambda's own console (or a previous Manifold run
crashed), a DB-based guard would happily overspend. The API is the source of
truth for money; our DB is just history. Costs one extra API call per launch.

## 2026-07-10 — Plain stdlib sqlite3 behind a lock, not an ORM or async driver

**Decided:** `db.py` uses `sqlite3` with `check_same_thread=False`, one
`threading.Lock`, WAL mode, and hand-written SQL.

**Alternatives:** SQLAlchemy (ORM), aiosqlite (async driver).

**Why:** This is a single-user local tool writing a few rows per launch;
every statement runs in microseconds, so briefly blocking the event loop is
harmless. An ORM adds a dependency and a layer of indirection to learn for
five queries. If contention ever appears, swapping in aiosqlite is contained
in one file. Boring and readable wins.

## 2026-07-10 — ConnectionManager = "where to dial" and nothing else

**Decided:** The `ConnectionManager` interface has exactly one method,
`dial_target(instance) -> host`. `direct-ssh` returns the public IP;
`tailscale` (Phase 3) will return the tailnet IP. Everything above the dial —
`ManagedConnection`, terminals, forwards, rsync — is shared code that never
branches on mode.

**Alternatives:** Subclass the whole connection stack per mode, or sprinkle
`if mode == "tailscale"` through the codebase.

**Why:** The spec demands the mode be "a swap point only". Making the
interface one method wide makes violations impossible to hide: if a feature
needs anything mode-specific beyond the address, the design is wrong and the
compiler-of-code-review catches it. Small interfaces are how you keep a swap
point honest.

## 2026-07-10 — One supervisor task per SSH connection; reconnect forever with capped backoff

**Decided:** `ManagedConnection.start()` spawns a supervisor coroutine:
connect, wait for the connection to close, reconnect with exponential backoff
(base 1s doubling to a 30s cap), repeat until deliberately closed. Instance
lifecycle ("active" per Lambda) and connection state ("connected" per us) are
tracked and displayed separately.

**Alternatives:** Reconnect only on demand when a command fails; give up
after N reconnect attempts.

**Why:** GPU boxes reboot, networks blip, and sshd comes up a beat after the
instance reports "active". A supervisor gives one place where state
transitions happen, which makes the dashboard's connection badge trustworthy.
We never give up because the fix for "instance is really gone" is
termination, which closes the connection object — not a silent timeout that
leaves a zombie card. The capped backoff keeps a dead host from being hammered.

## 2026-07-10 — Retry semantics: one attempt = one pass through (type + fallbacks)

**Decided:** Per attempt, try the requested type, then each fallback in
order; only `insufficient-capacity` moves to the next candidate. Between
attempts, exponential backoff (5s base, 120s cap), max 5 attempts. Any
non-capacity error fails the launch immediately. Fallbacks that would break
the budget guard are dropped at admission time, before the row is created.

**Alternatives:** Exhaust all 5 retries on the primary type before touching
fallbacks (slower to get a GPU); treat all errors as retryable (hides real
problems like quota or bad parameters behind minutes of pointless retries).

**Why:** The user's intent is "give me a usable GPU soon, prefer this type" —
cycling candidates each round gets capacity fastest while preserving
preference order. Budget-filtering fallbacks up front keeps the guard
absolute: no code path launches an over-budget type. The launched type and
its real hourly rate are recorded separately from the requested type, so cost
history stays honest.

## 2026-07-10 — `known_hosts=None` for instance SSH (trade-off, revisit)

**Decided:** The managed connection accepts the host key of a freshly booted
instance without verification.

**Alternatives:** Pin host keys by fetching them via the Lambda API (not
offered), or TOFU-persist the first-seen key per instance.

**Why:** A brand-new cloud instance has a brand-new host key, so there is
nothing to check it against on first contact; strict checking would just
break every launch. Persisting the first-seen key per instance id (proper
TOFU) is cheap hardening once instance identity matters — noted for Phase 3
when cloud-init could report the key out-of-band.

**Closed 2026-07-11:** see the TOFU host-key pinning entry below.

## 2026-07-11 — TOFU host-key pinning (closes the `known_hosts=None` debt)

**Decided:** `HostKeyStore` (`host_keys.json` next to the database, gitignored)
pins the host key presented on the FIRST connect to each host; every
reconnect must match the pin or the connect fails with an explicit
"host key changed" error. The orchestrator forgets a host's pin whenever the
instance is terminated (both Manifold-initiated and external terminations
detected at reconcile).

**Alternatives:** Fetching keys out-of-band via cloud-init (more moving
parts, and the sidecar channel itself rides SSH — circular); pinning per
instance id instead of per host (asyncssh validates by host, and the
supervisor reconnect loop only knows the host).

**Why:** First contact is unavoidably trust-on-first-use for a fresh cloud
instance, but everything after it need not be — reconnects are where a
long-lived supervisor would silently accept a swapped identity. Forgetting
pins at termination matters because Lambda recycles public IPs: a stale pin
would wrongly reject the next tenant of the address. Backend shutdown does
NOT forget pins (the instances keep running), so a backend restart
re-verifies against the original keys.

## 2026-07-10 — Billing timestamps: `launched_at` vs `active_at`

**Decided:** The `launches` table records both when Lambda accepted the
launch (`launched_at` — billing starts here) and when the instance became
reachable (`active_at`). Cost history uses `launched_at → terminated_at`.

**Alternatives:** One timestamp for "started".

**Why:** Lambda bills from launch acceptance, including boot time. Computing
cost from `active_at` would systematically undercount by a few minutes per
launch. Small thing, but the History page's numbers should survive
comparison with the real invoice.

## 2026-07-10 — App is built by a factory; uvicorn runs it with `--factory`

**Decided:** No module-level `app` object. `create_app()` takes settings and
injected clients; `create_default_app()` reads `MANIFOLD_MOCK` and is run as
`uvicorn app.main:create_default_app --factory`.

**Alternatives:** The common `app = FastAPI()` at module scope.

**Why:** A module-level app would construct the real Lambda client at import
time, so merely importing `app.main` (as every test does) would demand
credentials. The factory pattern keeps construction explicit, makes tests
first-class (each test builds its own app with mocks), and gives mock mode a
clean switch. Rule of thumb: side effects at import time eventually bite.

## 2026-07-10 — S3 adapter specifics worth writing down

**Decided:** `S3AdapterStorage` dials `https://files.<region>.lambda.ai`,
uses the filesystem's UUID (`id`) as the bucket name, and sets boto3's
checksum calculation/validation to `when_required`.

**Why:** All three facts come from Lambda's S3-adapter docs and are easy to
get wrong: the bucket is NOT the filesystem's human name, and without the
checksum settings newer boto3 versions send checksum headers the adapter
answers with `NotImplemented`. Recording them here saves the next debugging
session.

## 2026-07-10 — Dashboard polls the backend; no websockets, no data library

**Decided:** Client components fetch from the backend on a 2-5s interval via
one small `usePolling` hook. No SWR, no react-query, no websocket layer for
page state. Plain `fetch` with typed wrappers in `lib/api.ts`.

**Alternatives:** SWR/react-query (dependency for caching we don't need on a
localhost API with tiny payloads); server-sent events or websockets (real
push, but a second transport to build and debug before Phase 3 actually
needs one for telemetry streaming).

**Why:** The backend already persists every state transition, so polling
`GET /instances` + `GET /launches` renders the truth within two seconds —
good enough for a human watching a launch. Fewer moving parts now; the
websocket work arrives in Phase 3 where it pays for itself (live GPU
telemetry). Rule applied: add realtime transport when the data is realtime,
not for status badges.

## 2026-07-10 — The launch form contains zero rules

**Decided:** The form does not pre-validate region matches or budgets. It
auto-fills the region when a filesystem is picked (pure convenience, still
editable) and submits whatever the user chose; backend rejection messages
are displayed verbatim.

**Alternatives:** Duplicate the guard logic client-side for instant feedback.

**Why:** Project rule — guards live beneath all clients, and clients contain
no business logic. Duplicated validation drifts: the day the backend guard
changes, a client-side copy would lie. Showing the backend's own message
also proves at demo time that the dashboard and any future MCP agent hit the
identical wall.

## 2026-07-10 — Capacity-retry demo via env var, not a demo endpoint

**Decided:** `MANIFOLD_MOCK_CAPACITY_FAILURES=N` (mock mode only) scripts N
insufficient-capacity errors into the mock client at startup.

**Alternatives:** A `/debug/fail-next-launch` endpoint; a magic instance
name that always fails.

**Why:** Failure injection stays in process wiring, not in the API surface —
a debug endpoint would be one more thing clients could hit and one more
branch in production code. The env var reuses the same `scripted_launch_errors`
mechanism the tests use, so the demo exercises the exact code path the test
suite covers.

## 2026-07-10 — SSH key is chosen per launch, validated against Lambda's registry

**Decided:** `GET /ssh-keys` lists the account's registered key names; the
launch form offers them in a dropdown, `POST /instances` takes an optional
`ssh_key_name`, and `config.yaml`'s `ssh.key_name` is only the fallback
default. The orchestrator rejects (400) any key name not registered with
Lambda before calling the launch API.

**Alternatives:** Config-file-only (original Phase 1 design — user feedback:
"nowhere to enter the SSH information"); free-text input (invites typos that
would surface minutes later as a launch failure).

**Why:** The key must exist in Lambda's registry for the launch call to
succeed, so the honest UI is a dropdown of exactly those names. Validating
membership at admission keeps failures at the cheap end of the pipeline.
Note the private key path for the backend's own SSH client remains in
config.yaml; only the key NAME travels with a launch.

## 2026-07-10 — No prices on the Instances page (user decision)

**Decided:** The launch form and instance cards show GPU identity
(description like "1x A10 (24 GB PCIe)") and no hourly prices. The budget
guard still runs on live API prices; the History page keeps its cost column
(a spec deliverable) computed from Lambda-reported rates.

**Why:** Owner feedback at Gate 2: the mock-mode canned prices read as wrong
data, and the cards' job is tracking which GPU is which, not accounting.
Prices remain in the API responses so guards and history stay honest; the
dashboard just stops advertising them where they add noise.

## 2026-07-10 — Post-mortem: orphaned dev servers and a stale .next cache

**What happened:** Demo servers started in the background were never
actually killed (shell job tables do not survive between tool invocations),
so port 8000 was still taken when the owner ran the backend ("address
already in use"), and a `next build` ran while the orphaned dev server had
`.next` open — the mixed cache produced "module not found in the React
Client Manifest" errors on every page.

**Rule going forward:** kill dev processes by port (`lsof -ti :8000 :3000 |
xargs kill`), never by job id; and if dev-server behavior looks impossible,
`rm -rf .next` before deeper debugging.

## 2026-07-11 — Sidecar ships inside cloud-init, not fetched at boot

**Decided:** `build_user_data()` embeds the sidecar's source verbatim in the
cloud-init script (heredoc into /opt/manifold), runs it under systemd as a
loopback-only service.

**Alternatives:** Fetch from a URL at boot (needs somewhere public to host
it, plus a supply-chain surface); scp it after SSH comes up (adds a
provisioning step that can race jobs).

**Why:** The sidecar is one file far under Lambda's 1 MB user-data cap. What
an instance runs is exactly what this commit contains, the instance needs no
extra credentials or network fetch, and the version question ("which sidecar
is on that box?") answers itself: the one the launching backend shipped.

## 2026-07-11 — Tailscale dial target is the MagicDNS hostname

**Decided:** A tailscale-mode launch names the instance `manifold-<launch_id>`,
cloud-init joins the tailnet with that hostname (`tailscale up --ssh
--hostname=...`), and `TailscaleConnectionManager.dial_target()` returns the
instance name. The contract test asserts both managers expose exactly
{mode, dial_target} — nowhere for mode-specific logic to hide.

**Alternatives:** Query the tailnet for the node's 100.x.y.z IP via the
local `tailscale` CLI or Tailscale's API (extra dependency and credentials;
the IP is just what MagicDNS resolves anyway).

**Why:** The orchestrator host is on the tailnet, so the hostname resolves
like any other address — dialing a name keeps the swap point one line and
zero new dependencies. asyncssh does not care whether it dials an IP or a
name; everything above the dial stays byte-identical.

## 2026-07-11 — Safety hook is evidence, not a lock

**Decided:** `terminate(force=False)` asks the sidecar for unpersisted
ephemeral files and blocks with the file list (HTTP 409) if any exist. But
if the sidecar is unreachable — instance still booting, connection down,
orphan instance launched outside Manifold — termination proceeds.

**Alternatives:** Refuse to terminate whenever the check cannot run.

**Why:** The hook's job is preventing accidental data loss, not preventing
termination. A hard requirement would make an unhealthy or half-booted
instance unkillable from the dashboard while it bills by the minute — a
worse failure than losing scratch files the user was warned are ephemeral.
force=true remains the explicit override either way, and sync-then-terminate
is the safe path the dashboard offers first.

## 2026-07-11 — Telemetry: WS to the browser, polling over the SSH forward

**Decided:** The browser gets a real WebSocket from the backend
(`/instances/{id}/metrics/stream`). Behind it, `RealSidecarClient` polls the
sidecar's GET /metrics through a per-call SSH local port forward every 2s,
rather than holding a second long-lived WS through the tunnel.

**Alternatives:** Proxy the sidecar's own WS end-to-end through the forward
(same data rate, but a long-lived forward + WS client to supervise through
every SSH reconnect).

**Why:** The payload is a few hundred bytes every 2 seconds; polling over
the already-supervised managed connection delivers identical freshness with
one less stateful thing to babysit. The sidecar keeps its WS endpoint (it
costs nothing and a future client may want it); the browser-facing contract
is a WS either way, so swapping the internals later touches one class.

## 2026-07-11 — Template placeholders validated at load, ports forced to loopback

**Decided:** Templates are validated when loaded, not when run: every
`{{placeholder}}` in a command must be a declared parameter, every host
mount must start with `/workspace/ephemeral` or `{persistent}`, and declared
ports are published on 127.0.0.1 by the dispatcher regardless of what the
template says. Broken templates are surfaced in GET /templates' `errors`
map instead of silently vanishing.

**Why:** Load-time failure puts the error in front of the person editing
YAML, not the person dispatching a job hours later. The loopback rule is
enforced in the dispatcher (one place) rather than trusted to each template,
consistent with "nothing on the instance listens publicly except sshd."

## 2026-07-11 — Tasks validate twice: at enqueue and at dispatch

**Decided:** `POST /tasks` runs the template's parameter validation
immediately (bad requests fail with 422 at the door), and the dispatcher
re-runs it before rendering the docker command.

**Alternatives:** Validate only at dispatch (a typo sits silently in the
queue until an instance connects, maybe minutes later); only at enqueue
(the template YAML can change between enqueue and dispatch).

**Why:** The person is present at enqueue time — that is when an error is
cheap. The dispatch-time recheck covers the gap where a template was edited
or deleted while tasks were queued. Same principle as the launch guards:
fail at the earliest moment the failure is knowable.

## 2026-07-11 — One task at a time; a running task pins the instance

**Decided:** The dispatcher runs a single task at once, and the idle loop
skips entirely while any task is running. Idle = connected + no running
task + no activity (job or terminal) for the timeout, with the clock seeded
at connection time and reset by every dispatch/completion.

**Alternatives:** Concurrent tasks per instance (GPU contention chaos for
no benefit at max_concurrent_instances=1); counting time-since-last-log as
activity (a long quiet training epoch would read as idle — wrong).

**Why:** Serialized tasks match the one-GPU-instance reality and make logs,
idle logic, and failure attribution trivially understandable. The
"running task = alive" rule is the conservative one: better to keep a box
an hour too long than kill a fine-tune at 90%.

## 2026-07-11 — Idle termination reuses the safety hook, then syncs, then forces

**Decided:** Idle auto-termination calls the standard `terminate(force=False)`.
If the Phase 3 hook blocks (unpersisted files), the dispatcher syncs
ephemeral → persistent and retries with force=true; every step lands in the
audit log (demonstrated live at the gate: idle_termination → idle_sync →
terminated in one trace).

**Alternatives:** Idle-terminate with force=true directly (defeats the whole
point of the hook — unattended termination is exactly when data loss
happens); block and wait for a human (the machine bills all night).

**Why:** Unattended is when the safety hook matters most, and sync-then-
terminate is the only resolution that needs no human. The files end up in
`<filesystem>/ephemeral-backup/`, the box stops billing, and the audit log
tells the story next morning.

## 2026-07-11 — Capacity watches: notify by default, auto-launch double-gated

**Decided:** (James's feature request at Gate 3.) `POST /watches` registers
an instance-type + region watch; the dispatcher polls the catalog and flips
the watch to "available" when capacity appears. Auto-launch requires BOTH
`auto_launch` on the watch AND `watches.auto_launch_enabled: true` in
config.yaml, and goes through `request_launch` — budget, concurrency, and
region guards all apply (test-proven: an over-budget auto-launch watch sees
capacity but is refused, with the rejection audited).

**Alternatives:** Notify-only (capacity at 3am is gone by 8am — the user
called this "a game changer" precisely because reacting manually loses the
race); auto-launch by default (spending money unattended should need two
deliberate switches, not one checkbox).

**Why:** The double gate splits "what I want" (per watch) from "what I
permit" (global config), so an experimenting user cannot accidentally
arm unattended spending. Routing through the normal launch pipeline means a
watch can never become a guard bypass.

## 2026-07-11 — Terminal protocol: JSON control frames in, raw text out

**Decided:** The browser terminal WS sends JSON messages
(`{type: "input"|"resize", ...}`) and receives raw text frames of terminal
output. The backend bridges to an asyncssh PTY session
(`create_process(term_type=..., term_size=...)`) on the managed connection.

**Alternatives:** Binary frames both ways with a framing byte (what ttyd
does — more efficient, more code); running ttyd/gotty on the instance
(banned: nothing may listen publicly except sshd, and a web terminal
service is exactly the kind of thing that gets left running).

**Why:** Two message kinds do not justify a binary protocol on a localhost
link. Raw-text-out means the server needs no envelope parsing on the hot
path, and xterm.js consumes it directly. The mock shell sits behind the
identical bridge code — only the dialed connection object differs — so the
gate demo exercises the real WS handler, not a lookalike.

## 2026-07-11 — Mock shell instead of a local Docker container for the gate demo

**Decided:** `MockSSHConnection.create_process()` returns a tiny scripted
shell (prompt, echo, canned nvidia-smi/claude outputs). The Gate 5 demo and
tests drive the real WS bridge against it.

**Alternatives:** Run a local sshd container and have the backend really
SSH into it (closer to production, but adds a Docker dependency to the test
suite and still would not have a GPU, so nvidia-smi would fail anyway).

**Why:** The thing worth testing is Manifold's bridge: WS handling, PTY
plumbing, resize propagation, activity touching, teardown. That code is
byte-identical in mock and real mode. What a real sshd would additionally
prove (asyncssh's own PTY support) is upstream-tested. Real-instance
verification happens at the manual phase gate like every other phase.

## 2026-07-11 — Recent-files view: bounded sidecar walk, not inotify

**Decided:** (For James's "see files being added/moved/produced" ask.) The
sidecar's GET /storage/recent walks ephemeral + persistent roots, returns
files modified in the last N hours (default 24), newest first, hard-capped
at 20k entries scanned / 50 returned, with a `truncated` flag. Dashboard
polls it every 5s while the Files panel is open.

**Alternatives:** inotify/watchdog for true event streaming (persistent
storage is NFS, where inotify does not see remote writes — it would
silently miss exactly the files jobs produce); rsync --list-only diffing
(stateful, more moving parts).

**Why:** A bounded mtime walk is stateless, works identically on NFS, and
5-second freshness is plenty for "is my job producing outputs?". The scan
cap keeps a million-file HF cache from wedging the sidecar; the truncated
flag keeps the cap honest instead of silent.

## 2026-07-11 — TAO support is a template, not a feature

**Decided:** NVIDIA TAO Toolkit support ships as `templates/tao-train.yaml`
(task entrypoint + spec file + results dir, all on persistent storage), not
as dedicated backend/frontend code.

**Why:** This is the Gate 4 design paying rent: "TAO made easy" required
zero code because templates are data. The same holds for the next toolkit
James wants — the answer is a YAML file. If a workflow ever genuinely needs
new capability (e.g. multi-node), that is when code gets written.

## 2026-07-11 — MCP thinness is enforced by an import-allowlist test, not review

**Decided:** `mcp_server.py` may import exactly `os`, `typing`, `httpx`,
and the MCP SDK — a test parses the module's AST and fails on anything
else. The module lives in the same package as the backend for packaging
convenience (`manifold-mcp` console script), but structurally it can only
speak HTTP to the backend.

**Alternatives:** A separate package/venv for true physical isolation
(more honest still, but adds a second lockfile and install step to a
single-user local tool); code review as the enforcement mechanism (decays
the first time someone adds "just one" convenience import).

**Why:** "The MCP server is a thin client with no path around guards" is
the spec's hard rule; a rule is only real if a machine checks it. The AST
test turns an architectural intention into a failing build. Guard parity
is additionally proven behaviorally: the same over-budget launch through
the dashboard's HTTP path and the MCP tool returns byte-identical
rejection text.

## 2026-07-11 — MCP tools return errors as data, not protocol exceptions

**Decided:** Backend rejections come back to the agent as
`{"error": <the backend's exact detail>}` (plus `blocked` +
`unpersisted_files` for the termination hook) rather than raised MCP
errors. Every tool takes an optional `note`, and every call — success or
rejection — is POSTed to `/audit/agent` and shown on the Agent Activity
page. Audit posting is best-effort: an unreachable backend already failed
the real call, so a failed audit write must not mask the real error.

**Alternatives:** Raise protocol-level errors (clients render them
inconsistently, and several truncate the message — the guard's dollar math
is the most useful part); make audit writes mandatory (turns a logging
hiccup into a tool failure the agent then retries, double-logging).

**Why:** An agent that can read "Budget guard: … would bring hourly spend
to $22.32, over the $4.00 limit" can explain to its human exactly why it
stopped, or pick a cheaper GPU. Error-as-data with the backend's own words
keeps agents and humans looking at the same truth; the audit trail makes
the agent's whole session reviewable after the fact.

## 2026-07-11 — Phase 7: first-run setup through the dashboard

**What happened:** James started real mode with no .env; the backend
crashed at import of the real client and the dashboard showed blank
dropdowns with no explanation. Root cause: credentials were file-only and
the failure mode was silent.

**Decided:** Three pieces. (1) Real mode without a key now boots into an
`UnconfiguredLambdaClient` — every Lambda-backed endpoint returns 503 with
"No Lambda API key configured. Open the dashboard's Settings page…", and
the Instances page shows a banner linking to Settings. (2) A Settings page
accepts the key once, the backend VALIDATES it against the live Lambda API
before saving (an invalid key is rejected with Lambda's own message and
never persisted), writes it to .env preserving comments, and (3) hot-swaps
the running client through a `SwappableLambdaClient` wrapper — the launch
form goes live without a restart.

**Alternatives:** Keep .env-only setup with better docs (still fails the
"someone without Lambda knowledge" test); store secrets in SQLite or
browser localStorage (violates the secrets-live-in-.env rule and secret
hygiene — the browser never holds the key, it passes through one POST and
is never echoed back); require a restart after saving (simpler, but the
first-run experience should end with a working launch form, not another
terminal step).

**Why:** The dashboard is the product's front door; the first five minutes
should not require knowing what dotenv is. Validation-before-save turns
"why are my dropdowns empty an hour later" into "Lambda rejected this key"
at paste time. Secret hygiene held: booleans and counts in /settings/status,
key never logged, never audited, never returned.

## Phase 8 — reconnect-on-startup (2026-07-11)

**What:** On startup the backend calls `orchestrator.adopt_running_instances()`,
which lists live Lambda instances and re-establishes a `ManagedConnection` to
any that are `active` with an IP and not already tracked. Connection mode comes
from the launch history row, falling back to `default_connection_mode` for
instances launched outside Manifold.

**Why:** Before this, restarting the backend orphaned every running instance —
it kept billing on Lambda but the dashboard showed it `disconnected` with no way
to reconnect, forcing a terminate-and-relaunch. Surfaced live when a wrong SSH
key (config pointed at `id_ed25519` instead of the launch key) left an instance
stuck `reconnecting`; the only recovery was a restart, which then orphaned it.

**Design:** Best-effort — an unconfigured or unreachable Lambda client logs and
returns 0 rather than blocking boot (a startup hook must never crash the app).
Reuses the exact launch-path connection code via a shared `_open_connection`
helper, so an adopted connection is byte-identical to a freshly launched one
(same terminal, telemetry, idle detection). Adoptions are audited.

**Alternatives considered:** Persisting connection objects across restarts
(impossible — SSH sockets don't survive a process). Storing "last known
instances" in SQLite and trusting it (rejected: Lambda is the source of truth;
an instance may have been terminated out-of-band, so we must re-list live).

## Phase 9 — guided launch form + full region catalog (2026-07-11)

**What:** The launch form now walks GPU -> region -> filesystem. GPUs list
available types first (cheapest to priciest), out-of-capacity ones greyed and
unselectable. Region options are driven by the chosen GPU: regions with
capacity for it are selectable (a region where you already have a filesystem
wins ties), the rest are greyed with "not available for this type". Filesystem
narrows to the selected region. Added the full 12-region NA catalog with human
names (Virginia, Arizona, ...) and a `GET /regions` endpoint serving the whole
region universe so the form can grey out what a GPU can't use.

**Why:** James kept building invalid combinations (a us-east-1 filesystem with a
region the GPU wasn't in, or picking a region blindly) and hitting backend
rejections after the fact. Mirroring Lambda's own console flow — pick the GPU,
then see only the regions that GPU can actually run in — makes the invalid
combination unrepresentable in the UI. The backend guards stay the final
authority; this just stops the user reaching them by accident.

**Design:** `/instance-types` shape is unchanged (WatchPanel still consumes it);
region names live in a separate `/regions` endpoint so nothing breaks. Native
`<select>` with `disabled` options does the greying — no custom dropdown,
matches the console, stays readable. Auto-selection fills sensible defaults
(cheapest available GPU; a region where a filesystem exists) but never fights
an explicit choice.

## Phase 10 — in-dashboard chat with a served model (2026-07-11)

**What:** A Chat button on connected instance cards. `GET
/instances/{id}/model` reports whether a model server is live (a running
task whose template publishes a port — vllm-serve today) and which model.
`POST /instances/{id}/chat` relays an OpenAI-style chat completion to the
model's loopback port over an SSH local port forward and streams the SSE
response straight through to the browser. New `ModelClient` seam
(real = per-call port forward + httpx streaming, mock = canned SSE chunks),
mirroring `SidecarClient` exactly.

**Why:** James's original vision: download a HuggingFace model and talk to
it inside the dashboard. vllm-serve already served the model on the
instance's loopback; this adds the one missing hop, browser -> backend ->
SSH forward -> vLLM, without opening any new listener anywhere.

**Design choices:**
- Discovery, not registration: "a model is being served" is derived from
  the task queue (running task + template with ports), so there is no
  separate serving state to drift out of sync. Kill the job, chat closes.
- The relay passes vLLM's SSE bytes through untouched instead of
  re-encoding: the browser parses the standard OpenAI chunk format, and
  mid-stream failures are surfaced as a data: {"error": ...} event rather
  than a silently truncated reply.
- Chat traffic counts as activity (touch_activity per chunk), and a
  serving task already pins the instance alive via the running-task rule,
  so a conversation can't be idle-terminated mid-reply.
- Every chat call is audited (instance, message count, model) — message
  CONTENT is deliberately not logged.
- Known quirk: vllm-serve's `port` parameter changes the container port
  while the loopback mapping stays 8080:8080; chat uses the host side of
  the mapping, which is what the dispatcher actually publishes, so it
  works regardless. Cleaning up that parameter is cosmetic backlog.

## Phase 11 — Autopilot: a self-hosted model drives Manifold (2026-07-11)

**What:** Agent runs. Pick a brain (any instance serving a model via
vllm-serve), give a goal, and the backend runs the loop: send conversation
to the brain over the managed SSH connection -> expect ONE JSON action ->
execute it against Manifold's own guarded operations -> feed the observation
back. GPU A literally manages GPU B. New Autopilot page shows every run and
step live, with cancel; steps also land in Agent Activity under actor
"autopilot". Also: instances terminated out-of-band are now reconciled away
(card dropped, SSH supervisor reaped, history row closed), and the dashboard
marks stale data as stale when the backend stops answering (James hit both).

**Why this shape (the honest version):**
- A strict one-JSON-action-per-turn protocol instead of OpenAI tool-calls:
  vLLM's native tool-call support varies wildly by model; plain JSON is the
  thing 7B-class open models can reliably produce, and parse errors are
  bounced back as correction hints (3 consecutive failures end the run).
- The loop lives IN the backend, next to the guards, not in a client:
  launch_gpu IS orchestrator.request_launch, so budget/concurrency/region
  guards bind the autopilot with zero new enforcement code. Test-proven:
  an over-budget launch comes back as {"error": "Budget guard: ..."} data
  the model reads and adapts to.
- Caps everywhere: hard step ceiling (config autopilot.max_steps_cap),
  wait cap, per-turn chat timeout, MAX_CONSECUTIVE_FAILURES, fixed action
  allowlist (no shell, no arbitrary HTTP, no self-modification). Runs are
  cancellable; orphaned runs are marked failed at startup.
- Honest limits, stated in docs: a 7B open model is a mediocre long-horizon
  agent. The harness compensates (tiny action space, errors-as-data, hard
  caps), and the same guarded surface is what a heavyweight brain (Claude
  via MCP) uses for hard jobs. Autopilot is the self-sufficient tier, not
  the only tier.

**Alternatives:** LangChain/agent frameworks (dependency ban, and the loop
is ~200 lines); letting the agent shell into instances (unbounded blast
radius — refused); OpenAI-native tool calling (model-dependent, brittle on
small models).

## Phase 12 — File Bridge: SFTP over the managed connection, not S3 (2026-07-11)

**What:** Upload/download between this machine and an instance, everywhere:
POST /instances/{id}/files/upload (multipart) and GET .../files/download
(streamed), riding SFTP on the managed SSH connection. Dashboard: Upload
button + per-file Download links in the Files panel. MCP: upload_file /
download_file tools (auto-select when exactly one instance is connected),
so agents can round-trip artifacts. Paths are jailed to /lambda/nfs/ and
/workspace/ephemeral/ (normpath, then prefix check — traversal rejected);
relative paths land on the instance's persistent filesystem. Transfers are
audited and count as activity for idle detection.

**Why SFTP, not the S3 adapter:** the adapter exists only in a few regions
(James's Virginia filesystem has none), needs separate keys, and the SSH
connection is already supervised. SFTP works in every region with zero new
credentials. The S3-based Storage page stays for browse/delete without an
instance; the bridge requires a connected instance, which is honest — the
persistent filesystem is only reachable through one.

**Also:** sdxl-generate reference template. Its Python lives in a static
PYCODE env var and parameters arrive as argv, keeping the dispatcher's
shell-quoting at the top level of the command — the pattern for future
script-in-container templates (nested quoting is where injection bugs
breed). A 404 on download is detected by pulling the first SFTP chunk
BEFORE the response starts, so missing files are a real 404 rather than a
broken 200 stream.

## Phase 13 — OpenAI-compatible /v1 proxy (2026-07-11)

**What:** GET /v1/models and POST /v1/chat/completions (streaming +
non-streaming) at localhost:8000. Any OpenAI client — the openai SDK,
OpenClaw, IDE assistants — points its base_url at Manifold and talks to a
model served on an instance. Routes by the request's `model` (instance id,
then exact model id, then a lenient single-model fallback) to the serving
instance; the completion rides the managed SSH connection. Verified live
against the real `openai` Python SDK (models.list, chat, streaming).

**Why non-streaming got its own ModelClient method:** for stream=false we
POST to vLLM with stream=false and return its response object verbatim —
real `choices` and `usage` — rather than reassembling from SSE chunks
(which drops usage and risks a lossy reconstruction). stream=true relays
vLLM's SSE bytes untouched. Passing every other OpenAI param straight
through means temperature/top_p/stop/max_tokens all just work; the only
field we rewrite is `model`, forced to the real served id so vLLM accepts
it (this is what makes the lenient single-model route work for tools with a
hardcoded model name).

**Why the proxy launches nothing / has no budget guard of its own:** it
only reaches models ALREADY running, whose vllm-serve launch already
cleared the budget and concurrency guards. Cost is the instance's hourly
rate, already governed; there is no per-token spend to guard. Proxy use
touches idle-activity so a model in use isn't idle-terminated.

**Auth:** optional bearer via MANIFOLD_PROXY_KEY (.env, secret). Empty =
open, correct for the localhost-only default; set it before exposing the
backend past localhost. Errors are OpenAI-shaped ({"error": {message,
type, code}}) so real clients render them properly.

**Alternatives:** a full pydantic model for the request (rejected — the
OpenAI surface is wide and evolving; a permissive pass-through of the raw
JSON is more compatible and less brittle); reassembling non-streaming
responses from the stream (rejected — loses usage, more code, faithful
pass-through is simpler and correct).

## Post-13 — Model readiness probe: "serving" vs "ready" (2026-07-11)

**Problem (found in a next-move audit):** chat, the OpenAI proxy, and
autopilot all treated a model as usable the instant its vllm-serve task was
'running'. But that task goes running when the CONTAINER launches, while
vLLM then spends minutes pulling the image, downloading weights, and
loading the GPU before its API answers. On real hardware the dashboard
would advertise a model as available and every call would get
connection-refused for minutes — three features looking broken on first
real use.

**Fix:** `Dispatcher.model_ready(instance_id, task_id, port)` probes GET
/v1/models on the instance (via the previously-unused
`ModelClient.model_info`) and caches the verdict with a TTL — short (3s)
while loading so the UI flips promptly, long (30s) once ready. Every
model-using path now gates on it: `/instances/{id}/model` reports
serving + ready + status_detail; chat returns 503 "still loading" instead
of a connection error; `/v1/models` lists only ready models (a client
picking from the list can always use it); `/v1/chat/completions` returns a
clean 503 model_loading; autopilot refuses to start on a loading brain; the
chat panel shows a loading state and the autopilot brain picker only offers
ready models.

**Why a TTL cache, not a background loop:** the probe opens an SSH forward,
so doing it on every request (the chat panel polls every 5s) would be
wasteful; a background loop would probe instances nobody is looking at. On-
demand with a TTL probes only what's actually being used, at most once per
window. Keyed by task_id so a fresh serve gets a fresh verdict.

## Phase 14 — File Navigator: browse/sizes/delete on the sidecar, archive over SFTP (2026-07-11)

**What:** A real file browser on the instance card (Browse button): breadcrumb
navigation over both volumes, a Sizes lens (recursive per-child totals,
heaviest first — the "what is eating my filesystem" cleanup view James asked
for), delete with a type-of-guard (directories require recursive=true and a
UI confirmation; roots are never deletable), upload-into-this-folder, per-file
download, and whole-directory download as one .tar.gz.

**Where the logic lives, and why:** listing/usage/delete are SIDECAR endpoints
(/fs/list, /fs/usage, /fs/delete) rather than SFTP walks from the backend. The
sidecar runs on the box: os.scandir against local disk/NFS is orders of
magnitude faster than per-entry SFTP round trips from a laptop, the recursive
usage walk is bounded (MAX_SCAN_ENTRIES + truncated flag, same pattern as
/storage/recent), and the real implementation gets unit-tested against a temp
directory instead of a dict pretending to be a filesystem. Path jailing is
enforced INSIDE the sidecar (resolve + parent check against its roots), so the
backend relay cannot be tricked into escaping even if its own checks regressed.
Trade-off: new sidecar endpoints only exist on instances launched after this
commit — acceptable because instances are ephemeral by design.

**Archive:** tar.gz runs ON the instance (tar czf to a hashed temp under
/workspace/ephemeral/.manifold-archives), streams down over the existing SFTP
read path, temp removed after — compression happens where bandwidth is cheap,
and one click fetches a whole outputs directory instead of N file downloads.

**Gotcha recorded:** with `from __future__ import annotations`, a pydantic
model defined INSIDE create_app silently becomes a query parameter (FastAPI
resolves annotation strings via module globals) — request models in the
sidecar must live at module level. Found by the 422 in tests.

## Phase 15 — Data pipeline: script-run + llm-synthesize (2026-07-11)

**What:** Two templates that compose into James's scrape->synthesize
workflow. `script-run`: run any Python script from <filesystem>/scripts
with the whole persistent filesystem mounted rw at /data (requirements.txt
auto-installed; args passed as ONE shell-quoted string — argv[1] — keeping
the dispatcher's injection guard intact). `llm-synthesize`: map an
instruction over every JSONL/CSV record using the model served on the SAME
instance, writing {"record", "synthesis"} lines to synthesized/<name>.jsonl,
with a `limit` param for cheap quality checks before full runs. Plus
docs/data-pipeline.md (the candidate-research worked example).

**The enabling change — `network: host` for templates:** a synthesize
container must call vLLM, which another job publishes on the HOST's
127.0.0.1 — unreachable from Docker's default bridge (host-gateway only
reaches 0.0.0.0 binds). Templates may now declare `network: host`,
validated at load (only "" or "host"; mutually exclusive with `ports`,
since host networking has no mappings). Consistent with the hard rule:
host networking lets a container DIAL loopback; it creates no listener.
The synthesize->vLLM hop never leaves the box.

**Why stdlib-only PYCODE:** the synthesize script uses urllib/csv/json, so
python:3.11-slim starts in seconds with no pip step, and the model id is
auto-discovered from /v1/models rather than asked of the user twice.

**Never-run-template guard:** test_llm_synthesize_pycode_actually_runs
executes the template's embedded Python for real against a stub OpenAI
server (JSONL in, structured JSONL out, progress lines checked). The
sdxl-generate lesson: a template whose script has never executed is a bug
that ships silently.

## 2026-07-11 — Job exit codes: `set -o pipefail` in the dispatch wrapper

**Decided:** The remote command wrapper (`wrap_remote_command`) sets
`set -o pipefail` before piping container output through `tee`.

**Alternatives:** Drop the tee (lose the persistent on-instance log copy);
capture `PIPESTATUS[0]` after the fact (bash-only anyway and more moving
parts).

**Why:** A pipeline's exit code is the LAST command's. Ours ended in `tee`,
which always exits 0, so every job reported "succeeded" regardless of what
the container did. Found at the first real-hardware gate: two vllm-serve
jobs that crashed in seconds (GGUF repo, unsupported by vLLM) showed green,
and the llm-synthesize that then had no model to call showed green too.
Mock SSH always returns exit 0, which is exactly why the tests never caught
it — so the regression test executes the real wrapper in a real bash
(`test_wrap_remote_command_propagates_container_exit_code`), same lesson as
the never-run-template guard.

## 2026-07-11 — Idle auto-termination: 30 min default + per-instance switch

**Decided:** `idle.timeout_seconds` default moves 300 -> 1800. The instance
card shows the idle countdown, and a per-instance "Keep alive" switch
(persisted on the launch row, `keep_alive` column) disables idle
auto-termination entirely until switched back.

**Alternatives:** Keep 300s (cheap but hostile to interactive sessions); a
global on/off toggle (all-or-nothing loses the cost protection); pausing
the timer on dashboard polling (would make merely LOOKING at the dashboard
keep instances alive — too magical).

**Why:** During live testing the 5-minute timeout terminated the instance
mid-session between two manual steps; the user experienced it as data loss
("the instance totally disappeared"). Cost protection stays on by default,
but the user can now SEE the countdown before it acts and opt an instance
out explicitly. Terminal and job activity still reset the clock; the audit
log records both the switch and every idle termination.

## 2026-07-11 — llm-synthesize: preflight wait + resilient mapping (Phase 17)

**Decided:** The synthesize script (a) validates the input path up front,
(b) polls /v1/models until the served model actually answers (bounded by
MANIFOLD_SYNTH_READY_TIMEOUT, default 300s) instead of calling it once, (c)
retries a transient per-record error twice, (d) tolerates a malformed input
line by skipping+counting it rather than dying, and (e) parses JSON replies
(including ```json fences) into a `synthesis_json` field, flagging non-JSON
with `parse_error`.

**Alternatives:** Keep the thin one-shot script and rely on the operator to
sequence serve→ready→synthesize perfectly by hand (this is exactly what
failed at the first live gate — synthesize was queued against a model that
had crashed, and it died on a raw urllib traceback); parse JSON downstream
on the user's machine (defeats "synthesize into usable points seamlessly").

**Why:** The pipeline's value is that a cloud GPU feels self-sufficient; a
stage that crashes the instant timing is imperfect, or that hands back
double-encoded strings, breaks that. Every branch is covered by executing
the REAL embedded script against a configurable stub vLLM (never-run-guard
extended to eight cases: happy path, fenced JSON, prose, wait-for-ready,
retry, malformed input, missing input, no-model-fail-fast).

## 2026-07-11 — script-run: runner in an env var (fixes a quoting collision)

**Decided:** script-run's logic moved into a RUNNER env var invoked as
`bash -c "$RUNNER" manifold {{script}} {{args}}`, receiving script and args
as positional params ($1, $2). It also preflights that the script exists
(fail fast, exit 2, clear message) and caches pip downloads under
/data/.cache/pip on persistent storage.

**Alternatives:** Keep the inline `bash -c 'cd /data && ... python
scripts/{{script}} {{args}}'` wrapper.

**Why:** The inline wrapper was a latent bug. render_docker_command
shlex-quotes each {{param}} for a TOP-LEVEL shell context, but the params
were substituted INSIDE a single-quoted `bash -c '...'` string — so
`{{args}}`'s own single quotes collided with the wrapper's, e.g.
`bash -c '... python ... '--state TX''` fractures the argument. The mock SSH
only echoes, so no test caught it; the moment a real scraper passed args
with a space, argv would split wrong. The env-var/positional pattern (the
same one llm-synthesize already uses for PYCODE) keeps every substituted
value at the top level where shlex-quoting is correct. Caught by the new
execute-the-real-runner test, which asserts args-with-spaces arrive as one
argv[1]. Same never-run-template lesson, now applied to the scrape stage.

## 2026-07-11 — Sidecar diagnosis over the SSH channel

**Decided:** A read-only diagnostic (`app/diagnostics.py`,
`GET /instances/{id}/sidecar/diagnose`, "Diagnose" button on the telemetry
panel) probes the instance over the managed SSH connection when the sidecar
HTTP is silent, and classifies the cause: cloud-init still running,
cloud-init error, sidecar crashed (with the journal tail), sidecar starting
(up but not yet listening on 9411), or a transient forward failure (healthy
on the instance).

**Alternatives:** Leave the dead-end "sidecar not reachable yet" message;
add more retries to the forward (treats the symptom, not the cause).

**Why:** At the first live gate telemetry showed "not reachable yet" 13
minutes after boot with no way to tell whether cloud-init, the service, or
the SSH forward was at fault. The managed SSH connection is known-good when
this happens (the card shows "connected"), so the instance can be asked
directly. The probe is pure and injectable — classification is unit-tested
against canned probe outputs, so the logic is verified without hardware;
the live session confirms the root cause. Read-only shell only; it opens no
new listener and rides the one channel already trusted.

## 2026-07-11 — Model presets + model-id normalization (vllm-serve UX)

**Decided:** A curated catalog (`app/model_catalog.py`, `GET /model-presets`)
of ungated, VRAM-tiered models shown as click-to-fill chips under the
vllm-serve model_id field. The dashboard also normalizes model_id on submit:
a pasted `huggingface.co/owner/model` URL is reduced to `owner/model`, and
trailing whitespace/punctuation is trimmed.

**Alternatives:** Live HuggingFace API (browse trending) — a network
dependency and far more surface for a first version; free-text id only (the
status quo, which let a stray trailing ";" reach vLLM as part of the repo
id and fail the serve).

**Why:** "Is the model id all we need?" plus a fat-fingered `;` in the field
showed the id box is the friction point. Presets remove the typo path for
common models and answer "recommend by GPU" via the tier badge (A10 24GB vs
H100 80GB) without heavy plumbing. Presets are ungated on purpose so a first
serve needs no HuggingFace token; gated models (Llama, Gemma) need token
passthrough, deferred. The URL/trim normalization directly answers "would
pasting the URL be easier?" — now both work.

## 2026-07-11 — Job History: active/finished split with removal

**Decided:** The Jobs page splits Active (queued/running) from History
(succeeded/failed). Finished jobs can be removed one at a time
(`DELETE /tasks/{id}`, refused for a running job) or cleared in bulk
(`DELETE /tasks/finished`); both drop the task and its logs. Route order
puts the literal `/tasks/finished` before `/tasks/{task_id}`.

**Alternatives:** Keep one flat queue (what shipped) — finished jobs from
past sessions accumulate forever with no way to clear; auto-expire old
tasks (surprising, and history is sometimes worth keeping).

**Why:** Tasks persist in SQLite across instances and sessions (correct), but
the flat "Queue" list mixed a fresh failure with week-old successes and had
no clear affordance. Splitting active from history matches how the user
reasons ("what's running now" vs "what happened"), and explicit removal
keeps deletion a deliberate act. A running job cannot be removed, so history
cleanup can never orphan a live container.

## 2026-07-11 — Sidecar deps must target the service's interpreter

**Decided:** cloud-init installs the sidecar's deps with
`/usr/bin/python3 -m pip install --break-system-packages fastapi uvicorn
pynvml` (with a bare-pip retry and a non-fatal fallback), and ensures pip
for that interpreter first — matching the `ExecStart=/usr/bin/python3` the
systemd unit uses.

**Alternatives:** The old `python3 -m pip install ...` (bare); a virtualenv
for the sidecar (more moving parts on a single-file service); shipping the
sidecar as a container (heavier, and it needs host pynvml/NVML anyway).

**Why:** Strongly suspected root cause of the recurring "sidecar not
reachable yet" seen on every instance. On Lambda ML images `python3` in
root's PATH is often conda's, so a bare `pip install` puts fastapi/uvicorn
where `/usr/bin/python3` cannot import them; the service then crash-loops
(Restart=always) and never listens on 9411, so telemetry AND the file
browser (both sidecar-backed) fail together. Targeting /usr/bin/python3
explicitly, plus PEP 668 handling for newer Ubuntu, closes all three
plausible failure modes at once. Cannot be exercised without live spend, so
the guard is an invariant test: the fastapi install line must start with
`/usr/bin/python3 -m pip` and never regress to a bare `python3`. The new
Diagnose button confirms it on the next launch (service active + listening).

## 2026-07-11 — NVIDIA runtime configured every boot (fixes 126 on all jobs)

**Decided:** cloud-init runs `nvidia-ctk runtime configure --runtime=docker`
+ `systemctl restart docker` UNCONDITIONALLY (was gated inside
`if ! command -v nvidia-ctk`), adds `ubuntu` to the docker group, and runs a
boot self-test (`docker run --rm --gpus all nvidia/cuda ... nvidia-smi -L`)
whose verdict lands in /var/log/manifold-init.log.

**Alternatives:** Keep the gate (what shipped); configure the runtime at
image-build time (we do not build the image).

**Why:** Every job — even the trivial gpu-smoke — failed with exit 126
("OCI runtime create failed") once exit codes became honest. Root cause: the
runtime-configure step lived inside the toolkit-install guard, but Lambda
images SHIP the toolkit, so the guard was skipped and a freshly
get.docker.com-installed docker was never wired to the NVIDIA runtime;
`docker run --gpus all` then failed on every GPU job. The pre-pipefail tee
bug had masked this as "succeeded" since the beginning — GPU jobs never
actually ran. Configure is idempotent, so running it unconditionally is
safe; the boot self-test makes the next diagnosis instant (read the init log
from the in-app Terminal).

## 2026-07-11 — script-run env_file: API keys for scrapers

**Decided:** script-run takes an optional `env_file` param (a path on the
filesystem, e.g. `research/.env`); the runner sources it (`set -a; . "$ef";
set +a`) before the script runs, failing fast if the named file is absent.

**Alternatives:** Bake keys into the script (leaks into git); pass keys as
job parameters (they would show in the audit log and job card); a secrets
store (over-engineered for a single-user local tool).

**Why:** Research scrapers need API keys (news, FEC, etc.). Uploading a .env
to the persistent filesystem via Browse and naming it keeps secrets on the
instance's NFS, out of git and out of the job record, while the script reads
them from the environment as usual. Verified by executing the real runner
with a temp .env and asserting the variable reaches the script.

## 2026-07-11 — Connection reliability: keepalive + per-command timeout

**Decided:** The managed SSH connection sets `keepalive_interval=15s,
keepalive_count_max=3` (drop a silent link in ~45s), and
`ManagedConnection.run()` enforces `ssh.command_timeout_seconds` (default
120s) via `asyncio.wait_for`, with sync/archive passing a longer 600s bound
and job dispatch passing `timeout=None` (it streams for hours).

**Alternatives:** Rely on the OS TCP timeout (~15 min to notice a dead
path); no command ceiling (a stalled NFS mount wedges the request until the
client aborts).

**Why:** Best explanation for "backend errors appearing periodically" in
live testing. Without keepalive, a silently-dropped TCP path leaves the
supervisor showing CONNECTED for ~15 min while every sidecar/model/file call
hangs then 30s-aborts on the dashboard. Keepalive turns that into a ~45s
detect-and-reconnect. Separately, a command with no ceiling can hang
forever on a stalled mount; a bounded run fails just that call and leaves
the supervised connection up (a truly dead link is caught by keepalive, not
by wedged commands). A timeout raises ConnectionError, which callers already
handle as "couldn't run it."

## 2026-07-11 — Short-TTL cache on list_instances, with a guard bypass

**Decided:** `SwappableLambdaClient` caches `list_instances` for 2s,
invalidated on any launch/terminate WE initiate and on credential swap. The
concurrency/spend guard calls `list_instances(fresh=True)`, which always
hits the API and refreshes the cache.

**Alternatives:** No cache (every 2s dashboard poll — times N tabs, plus MCP
and capacity watches — hits Lambda's rate-limited API, a plausible source of
periodic 429s); cache without a guard bypass (two launches ~1s apart could
both read a stale "0 running" and both pass, doubling spend under a
max_concurrent=1 cap).

**Why:** The read path (dashboard view, reconcile) tolerates ≤2s staleness —
it already polls at that cadence — and invalidation-on-mutation means any
action taken through Manifold shows up immediately; only out-of-band console
changes wait out the TTL. The spend guard is the one caller where staleness
costs money, so it bypasses the cache unconditionally. The bypass is a
`fresh` kwarg on the LambdaClient interface (ignored by non-caching
implementations), keeping the guard's data source explicit at the call site.

## 2026-07-11 — Instance panels survive transient reconnects (no more flap)

**Decided:** InstanceCard latches `everConnected` once the SSH state first
reaches "connected", and gates the action buttons AND the terminal/files/
browse/chat/telemetry panels on that latch instead of the live
`connection_state`. The card still disappears when the instance leaves the
list (terminated).

**Alternatives:** Keep gating on the live state (what shipped); add
auto-reconnect to each panel's socket (more code, and a fresh shell loses
state anyway).

**Why:** During a heavy load (downloading a ~15 GB model), the supervisor
can briefly flip CONNECTED → reconnecting → CONNECTED. Gating on the live
value unmounted and remounted the whole control row on every blip — the
"terminal kept disappearing and reappearing" the user reported. Latching
keeps the UI stable; each panel already surfaces its own connection status,
so a real drop is still visible without tearing the card apart. Complements
the Phase 20 keepalive, which makes those flips rarer in the first place.

## 2026-07-11 — Claude CLI on PATH; honest model-loading copy

**Decided:** cloud-init adds `~/.local/bin` to PATH via
`/etc/profile.d/manifold-path.sh` and `.bashrc`, so `claude` resolves in a
fresh Open Terminal shell. The chat panel's loading state reframes the
readiness-probe error as expected-while-downloading and points to the job
Logs for real progress.

**Why:** The Claude installer warned "~/.local/bin is not in your PATH", so
the CLI it just installed wasn't runnable without manual PATH surgery. And
the chat panel surfaced the raw probe error ("Server disconnected without
sending a response") while a model was merely still downloading (VRAM 0.4/22
GiB confirms it never loaded), which reads as a crash. Both are honesty/UX
fixes, not behavior changes: PATH makes the pre-installed tool usable, and
the copy tells the user what's actually happening instead of alarming them.
(Interactive Claude sign-in on a headless box remains manual — that is
inherent, not something cloud-init can pre-solve.)

## 2026-07-11 — Finding: reconnect_on_startup is genuine restarts, not over-logging

**Investigated (Prompt A):** Agent Activity showed dozens of near-identical
`reconnect_on_startup` rows, ~one per minute.

**Finding:** NOT over-logging. The event is emitted in exactly one place —
`Orchestrator.adopt_running_instances()` (orchestrator.py), guarded by
`if adopted:` — and that method is called from exactly one place: the
FastAPI `lifespan` startup handler (main.py), once per process start. There
is no loop and no repeated call; grep confirms a single call site. Each row
therefore corresponds to a real backend restart that genuinely re-adopted a
running instance.

**Root cause of the frequency:** the dev server runs with `--reload` (see
CLAUDE.md). During active development every save to a `backend/app/*.py`
file restarts the process, and each restart legitimately re-adopts the
still-running instance and writes exactly one audit row. With a live
instance and a burst of edits (shipping several phases), that is dozens of
honest restarts. In production (no `--reload`) it fires once per real start.

**Decision:** do NOT change the emit — it is correct (once per actual
startup, only when something was adopted). Two changes instead: (1) the
Agent Activity UI collapses consecutive identical events into one counted
row with a time range, so N restarts read as "reconnect_on_startup ×N,
9:34–9:42", and (2) a note in CLAUDE.md that `--reload` restarts are
expected during development. Behavior unchanged; only the display and the
docs.

## 2026-07-11 — Cost estimation + right-size hint: median history, VRAM-keyed threshold

**Context (Prompt C):** show a pre-launch cost/runtime estimate for a job,
and a post-run utilization verdict with an optional "you could use a smaller
GPU" hint. Everything here is presentational and advisory: it reads existing
SQLite (launches, tasks) plus a new lightweight telemetry table, and never
touches the launch/termination path. It recommends; it never overrides a GPU
choice.

**Estimate — median of same template + same GPU type.** `estimate_job`
(estimates.py, a pure function) takes the durations of past *succeeded* runs
of this template on this instance type and reports the **median** minutes,
priced at the type's hourly rate (`minutes/60 * rate`).

- Median, not mean: run times are right-skewed (one stuck run at 4x the
  norm shouldn't drag the estimate up). The median is robust to that.
- Confidence tiers, surfaced in the UI so the number is never oversold:
  - `>= 3` matching runs -> **measured** (`MEASURED_MIN_RUNS = 3`).
  - `1-2` runs -> **rough** ("still learning"): real data, but too little
    to trust as a median.
  - `0` runs -> **rough**, falling back to a coarse per-template default
    (`DEFAULT_MINUTES`) explicitly labeled "no history yet".
  - Server templates (vllm-serve) have no fixed runtime -> **none**: we show
    "runs until you stop it, $X/hr" instead of a fake total.
- Timing is *already* persisted (task started_at/finished_at), so estimates
  sharpen automatically as history accrues. Nothing new to record for this.

**Right-size hint — keyed on PEAK VRAM, not average utilization.** The single
most important safety property: **a false "downsize" that OOMs the next run
destroys trust**, so the hint is deliberately hard to trigger.

- We key on **peak VRAM used / total VRAM**, because VRAM is what actually
  OOMs a job. Average SM utilization can look low on a memory-bound job that
  still needs every GB, so utilization is *shown* but never gates the hint.
- Threshold `RIGHT_SIZE_VRAM_FRACTION = 0.45`: the hint fires only if peak
  VRAM stayed at or below 45% of the card. Rationale: at <=45% peak, the job
  fits with room to spare on a card roughly half the size, so a smaller tier
  is genuinely plausible. A **gray zone** of 0.45-0.65 says "some headroom"
  but makes **no** downsize call, because a run peaking near 60% could exceed
  a half-size card once inputs grow. Above 0.65 the card was well used and we
  say nothing.
- Minimum evidence `MIN_SAMPLES_FOR_HINT = 5`: with fewer than 5 telemetry
  samples we refuse to call it ("limited telemetry"). A job could spike VRAM
  in a window we didn't sample; a handful of readings can't rule that out.
- The hint always names the observed peak and stays advisory ("you *could*
  try a smaller GPU"), never an instruction. Manifold does not change the
  selection.

**Telemetry persistence.** The verdict needs history, and metrics were
previously live-only. Added a `telemetry_samples` table and a dispatcher
sampler loop that records one sample per connected instance every
`telemetry.sample_seconds` (default 30s) by reading the existing sidecar over
the managed SSH connection. This is additive and off the launch path: no
guard, launch, or termination logic changed. Nothing new listens on the
instance (still sidecar-on-loopback only).

**Alternatives considered:** (1) gate the hint on average utilization —
rejected, it OOMs memory-bound jobs. (2) Mean instead of median — rejected,
skewed by stuck runs. (3) A single confidence-free number — rejected, it
would present a 1-run guess and a 20-run median as equally trustworthy. (4)
Auto-selecting the smaller GPU — rejected outright per the brief: recommend,
never override.

## 2026-07-12 — Queue-then-launch (auto-manage): v1 is sequential, sharing deferred

**Context (Prompt B):** let a user queue a job with NO instance running and
have Manifold own the whole lifecycle: wait for a slot, launch, run, sync
outputs, terminate. The zero-waste headline: a GPU exists only while there is
work for it.

**Decided:** ship v1 as a **sequential per-job lifecycle**, and defer
instance *sharing* (reusing one box across several compatible jobs) to a
follow-up. Each auto-managed job drives its own instance through:

    waiting -> launching -> ready -> running -> syncing -> terminating -> done

At most one auto-managed job holds the single-instance slot at a time; the
next waits its turn. A new dispatcher loop (`_auto_manage_loop`) advances one
job per tick and is **stateless across ticks** (it reads the job's lifecycle
from SQLite), so a backend restart resumes wherever the job left off.

**No guard is duplicated or bypassed — the queued path calls the SAME
functions the dashboard does.** Concretely:
- launch = `orchestrator.request_launch(...)` (budget, concurrency,
  region-filesystem match, capacity retry all apply, unchanged);
- dispatch = the existing `_task_loop` / `_run_task` (the job binds to its own
  instance, see below);
- sync = `orchestrator.sync_ephemeral(...)`;
- terminate = `orchestrator.terminate(..., force=False)` (the Phase 3 safety
  hook still runs).
The lifecycle loop is glue that sequences these; it contains no guard logic.

**Wait-vs-fail without re-deriving the guards.** `LaunchRejected` now carries
a `reason_code`. On a rejected launch the lifecycle classifies:
- `concurrency` (the single slot is busy, e.g. a manual instance is up) ->
  stay in `waiting`, retry next tick. Never fails the job.
- `budget` / `validation` / `mode` -> can never be admitted -> fail the job
  with the guard's own message (Gate B: an over-budget job is rejected with a
  clear reason and NO instance is ever created).
The classification reads only which check refused; it does not recompute the
budget or concurrency math (single source of truth stays in the orchestrator).

**Dispatch binding.** The dispatcher previously ran any queued task on the
first connected instance. That is now `_pick_dispatchable`, which binds:
- an auto-managed job runs ONLY on the instance its own lifecycle launched,
  and only once that instance is `ready` (connected);
- a manual job runs on any connected instance NOT owned by an auto-managed
  lifecycle.
So a manual job never lands on a box about to be torn down, and an
auto-managed job never hijacks a manually launched box. Scanning (not just
the oldest task) stops a waiting job of one kind from head-of-line-blocking a
ready job of the other.

**Every state transition is audited** with the job id and (once it exists) the
instance id: `auto_manage_launching/ready/running/syncing/terminating/done`,
plus `auto_manage_waiting`, `auto_manage_failed`, `auto_manage_cancelled`,
`auto_manage_terminate_blocked`.

**Alternatives:** concurrent tasks per instance (already rejected,
DECISIONS.md 2026-07-11 "One task at a time"); a separate dispatch path for
auto jobs (would duplicate the well-tested `_run_task`); failing a job the
moment a slot is busy (wrong: the slot frees, so waiting is correct).

**Why sequential first:** under `max_concurrent_instances = 1` the two
existing invariants (one instance, one task at a time) already serialize
everything. Sequential per-job lifecycle drops onto that cleanly and is
provably safe. Sharing needs a compatibility + drain + ownership model and a
few semantic calls (below), so it was split out deliberately (James approved
this split).

## 2026-07-12 — Auto-manage vs idle-termination and keep-alive: the lifecycle owns teardown

**Decided:** an instance an in-flight auto-managed job owns is **exempt from
the idle loop and the manual keep-alive switch**. `_check_idle` skips every
instance in `db.auto_managed_instance_ids()` (jobs whose lifecycle is
launching/ready/running/syncing/terminating), keep-alive or not.

**Why:** the auto-manage lifecycle already owns teardown (sync -> terminate).
If the idle loop also tried to terminate the box, the two would race during
the windows where no task is "running" (between `ready` and dispatch, and
during `syncing`/`terminating`). Skipping owned instances makes the lifecycle
the single terminator. The idle loop remains the **backstop**: the moment a
job reaches a terminal lifecycle it drops out of the owned set, so a box that
somehow outlives its lifecycle still gets reaped by idle. Keep-alive stays a
manual-instance concept; an ephemeral auto-managed box is not something you
keep alive.

**Termination blocked = surface, never force (differs from the idle flow).**
The idle loop, being fully unattended, does sync-then-force. Auto-manage does
NOT: per the brief, after the intended sync it calls `terminate(force=False)`,
and if the safety hook still finds unpersisted files it **surfaces the block
and leaves the box running for review** (audited as
`auto_manage_terminate_blocked`), exactly like the manual flow. The lifecycle
loop keeps retrying `force=False`, so the instant the user syncs/clears the
files (or terminates manually) the job completes on its own. A false
force-terminate here would be an unattended data-loss path, which is exactly
what the hook exists to prevent.

## 2026-07-12 — Recorded answers for the instance-SHARING follow-up (pending confirmation)

The sharing optimization (reuse one box across compatible auto-managed jobs,
terminate after the last) was deferred from v1. James asked to record the
answers to the three semantic questions here so the follow-up has a spec.
These are my recommended defaults, consistent with this codebase's
conservative posture; confirm or amend before building sharing.

- **(a) What is "compatible"?** Byte-identical: same instance_type AND region
  AND filesystem. It is the only definition that is provably safe without a
  GPU-substitutability matrix (is an A100 an acceptable stand-in for an A10
  job? memory, price, and availability all differ). Looser matching can come
  later; exact-match is the safe first step.
- **(b) May auto-manage reuse or tear down a MANUALLY launched instance?**
  No. An auto-managed job only ever reuses or terminates instances its own
  lifecycle launched (ownership tracked on the launch row). Tearing down a
  human's box would be surprising and destructive; silently commandeering one
  blurs ownership. v1 already behaves this way (an auto job waits for a slot
  rather than touching a manual box).
- **(c) A compatible job arrives while the box is DRAINING toward teardown —
  reclaim it?** Yes, but only in the narrow window before `terminate()` is
  actually in flight: if a compatible job appears while the instance is still
  up and teardown has not been called, cancel the teardown and reclaim the box
  (that is the whole efficiency win). Once `terminate()` has been invoked, let
  it complete and the new job launches fresh, rather than racing an in-flight
  termination.

Implementing sharing on these answers still requires: a compatibility match in
the dispatcher, an ownership flag + a drain/reference-count so teardown fires
only after the LAST compatible job, and idle-loop reconciliation for the
shared case. That is the "more than trivial work" that kept it out of v1.

## 2026-07-12 — Template audit: verify every image against its registry, findings per template

**Context (Phase 25):** whisper-batch failed live — `docker pull
ghcr.io/speaches-ai/faster-whisper-server:latest-cuda` returned "denied"
(exit 125), meaning the GPU booted and billed just to discover the image was
gone. vllm-serve had also failed live (exit -1 AFTER a successful pull).
James asked for a full audit of all 8 templates and a rewrite of anything
unverifiable.

**Method:** no docker daemon was available locally, so every image was
checked against its registry's OCI/Docker v2 HTTP API (manifest GET with
anonymous token exchange) — which is the stronger check anyway, because it
verifies exactly what an instance's anonymous `docker pull` sees. For
vllm-serve, the image's config blob was fetched to read its REAL entrypoint
rather than guessing from docs.

**Findings, per template (audited 2026-07-12):**
- axolotl-finetune / `axolotlai/axolotl:main-latest` — EXISTS, kept.
- gpu-smoke / `nvidia/cuda:12.4.1-base-ubuntu22.04` — EXISTS, kept.
- llm-synthesize / `python:3.11-slim` — EXISTS; but the template had the
  env-script expansion bug (next entry): it was a SILENT NO-OP.
- script-run / `python:3.11-slim` — EXISTS; same silent no-op bug.
- sdxl-generate / `huggingface/transformers-pytorch-gpu:latest` — EXISTS;
  script survived but multi-word prompts were split apart (same entry).
- tao-train / `nvcr.io/nvidia/tao/tao-toolkit:5.5.0-tf2.11.0` — MISSING
  (nvcr 404). The live tag list shows the 5.5.0 TF2 image is `5.5.0-tf2`;
  the `-tf2.11.0` naming stopped at 5.0.0. Fixed to `5.5.0-tf2` (verified).
- vllm-serve / `vllm/vllm-openai:latest` — image EXISTS; the command was
  wrong. The image config's entrypoint is `["vllm", "serve"]`, and
  `vllm serve` takes the model as a POSITIONAL argument. The template passed
  `--model <id>`, which the CLI rejects — hence exit -1 after a good pull.
  Fixed: model is now positional; `--max-model-len/--port` stay as flags.
- whisper-batch / `ghcr.io/speaches-ai/faster-whisper-server:latest-cuda` —
  NOT ANONYMOUSLY PULLABLE (ghcr denied), matching the live failure, and its
  `python -m scripts.batch_transcribe` entrypoint was never verifiable.
  REWRITTEN (next-but-one entry).

**Rule going forward:** never reference an image (or an image's internal
script) that has not been verified against its registry. The backend now
enforces the image half automatically (preflight entry below).

## 2026-07-12 — Env-script templates: the host shell was eating $PYCODE/$RUNNER

**Found during the audit (worse than the image bugs):** three templates ship
their program in an env var and run it via the container shell. The rendered
`docker run ... -e 'PYCODE=...' image python -c "$PYCODE" args` is executed
by the INSTANCE's shell — where PYCODE is not set. The double-quoted
`"$PYCODE"` was expanded to empty ON THE HOST, so:
- llm-synthesize ran `python -c '' ...` — a SILENT NO-OP that exits 0 and
  reports "succeeded" while synthesizing nothing;
- script-run ran `bash -c '' ...` — same silent no-op;
- sdxl-generate kept its script (it was inside single quotes) but had
  `{{prompt}}` INSIDE those quotes, so a multi-word prompt was word-split
  into separate argv entries (prompt "a red cat" generated images of "a").

**Fix — one pattern for all env-script templates:**
    command: bash -c '<script using $VAR and "$@">' argv0 {{param}} {{param}}
The single quotes stop the host shell from touching `$VAR` (the container
shell expands it, where the env IS set); parameters stay at the top level
where the dispatcher's shlex-quoting is correct, and reach the script as
intact positional args via `"$@"`. script-run uses `eval "$RUNNER"` inside
the quotes (eval sees the same positional params).

**Enforcement:** tests/test_template_quoting.py simulates the instance shell
with a fake `docker` that records its argv, then asserts (a) the `-e VAR=`
body is present, (b) the container command still contains the LITERAL $VAR
(host did not expand it), and (c) a multi-word parameter arrives as ONE
argument. Any regression to the unquoted form fails CI.

**Why the old form looked fine:** the previous script-run comment claimed
putting params inside `bash -c '...'` "collides the quotes" — true — but the
"fix" moved the VAR reference outside the single quotes, which is exactly
what handed it to the host shell. The empirical fake-docker simulation is
what caught it; eyeballing quoting did not.

## 2026-07-12 — whisper-batch rewritten: verified base + a transcriber Manifold owns

**Decided:** whisper-batch now runs on
`pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime` (manifest verified; cuDNN 9
is what CTranslate2, faster-whisper's backend, needs on CUDA 12), does
`pip install faster-whisper` at container start (~30s), and runs a ~65-line
transcriber script that LIVES IN THE TEMPLATE (PYCODE env), not inside a
third-party image. Same contract as before: reads /data/input, writes
<name>.srt + <name>.json to /data/output (persistent transcripts/), HF cache
on persistent storage, per-file failures logged but never fatal, exits
nonzero if nothing transcribed.

**Alternatives:** another prebuilt whisper image (same third-party risk that
just burned us — the speaches image vanished/went private under ghcr);
building and hosting our own image (infrastructure Manifold does not have);
WhisperX (heavier deps for no requirement).

**Why:** the base image is an official, verifiable artifact; the script is
in-repo where it can be reviewed, tested (its syntax is ast-checked in CI
via the quoting test loading the template) and fixed without waiting on
anyone's registry. The ~30s pip install per run is the explicit price of
owning the moving part; pin a custom image later if whisper becomes hot.

## 2026-07-12 — Image preflight: never boot a GPU to discover a missing image

**Decided:** before an auto-managed job launches (and before ANY job is
dispatched), the backend verifies the template's image manifest exists in
its registry (`app/image_checker.py`, Registry v2 API with anonymous token
exchange — exactly what the instance's anonymous `docker pull` does). A
definitively-missing image (404, or 403/denied where registries hide
missing-vs-private) fails the job immediately as
"image not found: <image>" with ZERO launches; the manual path fails it
before any docker command reaches the instance, audited as
`task_image_missing`.

**Fail-open on anything undetermined** (network blip, a registry that will
not answer anonymous existence queries): the job proceeds and, worst case,
dies at docker pull on the instance — exactly the pre-preflight behavior, no
worse. A flaky checker must never become a wall in front of every launch.
Known limit: ghcr.io returns the same opaque denial for missing and private
repos AND refuses anonymous token exchange for nonexistent ones, so ghcr
images are usually "undetermined" (fail-open). docker.io and nvcr.io — every
image the templates use today — give definitive answers. Results are cached
5 minutes per image.

**Wiring:** mock mode injects MockImageChecker (offline, approves everything,
overridable per test); production wiring gets RealImageChecker; a test
harness that injects a lambda_client without a checker gets preflight OFF so
the suite can never touch the network by accident.

**Also fixed while wiring:** a dispatch-time failure (missing image, bad
parameters) finishes an auto-managed job's task WITHOUT it ever reaching
'running'. The lifecycle previously idled at 'ready' waiting for dispatch —
leaving the launched box up forever, and the idle loop deliberately skips
auto-owned instances. 'ready' now runs the same settled-check as 'running',
so the lifecycle still syncs and terminates the box (test:
test_auto_job_torn_down_after_dispatch_time_failure).

## 2026-07-12 — Chat tools: the served model gets guarded arms

**Context:** the in-dashboard chat relayed text only, so the model (which is
stateless text-in/text-out) could not see the filesystem or start work —
James expected "one synergetic system where the instance runs the model and
the model can talk to the instance and filebase".

**Decided:** the chat endpoint gains a tools mode (`tools: true`, the panel's
default). The backend runs the loop, Autopilot-style: the model replies with
one JSON action, the backend executes it through EXISTING guarded paths and
feeds the observation back; plain text ends the loop as the final answer.
Tool surface (chat_tools.py): list_files / read_file (sidecar + managed SSH,
confined to the file-navigator roots, 16 KB head-read cap), list_templates /
run_job (the same coerce + queue path as everyone else), get_job_status /
get_job_logs. No shell, no HTTP, no launch/terminate from chat — that stays
Autopilot's job with its run ledger and step caps. Every tool call is
audited (actor "chat"). Max 8 tool calls per user message.

**Trade-off:** tools mode answers arrive turn-at-once (the backend must see
the full reply to detect a tool call); the Tools toggle off restores pure
token streaming. UI also gained: tool-call progress lines, a vertically
resizable conversation area (CSS resize-y), and image attach via drag/drop
or button — sent as OpenAI image_url content parts, which only vision models
(e.g. Qwen2.5-VL) can read; the panel says so next to pending images.

## 2026-07-12 — Model presets refreshed (July 2026) + tensor_parallel for cluster serves

**Decided:** replaced the Qwen2.5-era preset catalog with current popular
open-weight models, every repo id verified against the HF API on 2026-07-12
(exists, gated=False, so vllm-openai pulls with no token): Qwen3-4B/8B/14B,
openai/gpt-oss-20b/120b, Qwen3.6-27B (+FP8), Qwen3.6-35B-A3B-FP8,
tencent/Hy3-FP8, zai-org/GLM-5.2-FP8. Tiers map to Lambda's actual GPUs:
A10 24GB, A100 40GB, H100 80GB, 8x H100 (640GB), 8x B200 (1.4TB).

**Sizing corrections vs the request:** Qwen3.6 does fit a single H100
(27B bf16) and even an A100 40GB (27B-FP8) — as asked. But Hy3 is a 295B
MoE: it does NOT fit one H100; the FP8 checkpoint (~300GB) needs the 8x H100
cluster. GLM-5.2 is 744B (~750GB FP8): not one B200, the 8x B200 cluster.
Presets say so in their tier/notes rather than offering a serve that OOMs.

**Enabler:** vllm-serve gained a `tensor_parallel` parameter (default 1 —
existing single-GPU serves unchanged) appended as --tensor-parallel-size;
cluster presets carry {"tensor_parallel": 8} and the Jobs page seeds a
preset's extra parameters into the form alongside the model id.

## 2026-07-12 — Night hardening pass: dark theme as tokens, distillation loop closed, SGLang added

**Dark theme via palette remap, one file.** The dashboard was authored light
and users saw it through the browser's forced dark mode (muddy, accidental).
Now globals.css IS the theme: Tailwind v4 @theme re-points the palette the
components already use, so class names keep their ROLE (white = card
surface, zinc-50 = canvas, zinc-900 = primary text / inverted buttons,
zinc-950 = terminal blocks; accent -50/-100/-200 tints become dark glass,
-700/-800/-900 text lightened). Zero component sweep; the ~10 places where
the role genuinely flips (light text on log blocks, white text on saturated
buttons, decorative separators) were hand-fixed. Fonts: Space Grotesk (UI) +
JetBrains Mono (terminal surfaces, section headers, wordmark) via next/font.
One brand accent (teal phosphor) used only for selection, focus, the canvas
glow, and the wordmark cursor. Alternatives: hand-editing every component
(hundreds of class changes, drift forever) or CSS filter inversion (breaks
images and shadows). The remap centralizes taste per the design-tokens rule.

**Distillation loop closed (teacher -> data -> student).** llm-synthesize
gained output_format=alpaca ({"instruction","input","output"} rows) and
axolotl-finetune now mounts synthesized/ read-only at /data/synthesized, so
the teacher's output trains the student with zero file shuffling. The whole
walk (serve teacher, synthesize, LoRA fine-tune, use the adapter) is
docs/distill-your-own-model.md, with honest costs and caveats (gated
students need an HF token Manifold does not pass yet).

**sglang-serve template.** SGLang is the other major OpenAI-compatible
serving engine (LMSYS); its RadixAttention reuses shared prompt prefixes
automatically, making it faster than vLLM for agent/RAG workloads that
resend long system prompts (vLLM stays the default for one-off prompts and
has the broader hardware support). Because both expose the same API, the
template is a sibling of vllm-serve: same loopback-only publish, same HF
cache mount, same ports block - so chat, the /v1 proxy, Autopilot, and
llm-synthesize work against it unchanged (find_serving_task keys on
ports + model_id, both present). Image + entrypoint verified against the
registry (nvidia passthrough entrypoint; full launch command supplied).

## 2026-07-12 — Desktop packaging: Tauri shell around ONE frozen process

**Context:** turn localhost Manifold into a downloadable .dmg/.msi. James
chose Tauri v2 over pywebview (no installer/updater story) and Electron
(~200MB Chromium for no gain).

**Shape (two layers, one process of substance):**
- The dashboard already prerendered every route statically, so
  `output: "export"` makes it plain files that FastAPI serves at `/`
  (mounted LAST; API routes win). No Node at runtime.
- PyInstaller freezes backend + templates/ + sidecar + config default + the
  exported UI into one ~39MB binary (`backend/desktop.py` entrypoint,
  loopback-only). This binary alone IS the product; the shell is chrome.
- Tauri spawns it as a sidecar, shows a themed splash until the port
  answers, navigates the native window to it, and kills it on exit. If the
  port already serves (dev backend running), it reuses instead of spawning
  a duplicate.

**Path split that makes packaging safe** (config.py): RESOURCE_ROOT
(read-only bundle assets; sys._MEIPASS when frozen) vs DATA_ROOT (mutable
state: .env, config.yaml, manifold.db, host_keys.json) which moves to
~/Library/Application Support/Manifold (mac) / %APPDATA%\Manifold (win).
First run scaffolds the dir and seeds config.yaml from the bundled default.
Development behavior is byte-identical (both roots = repo root), which is
why the whole suite passes untouched.

**Frontend URL detection** (`dashboard/lib/backend.ts`): one source of
truth. Same-origin when served by the backend, localhost:8000 under the
:3000 dev server, NEXT_PUBLIC_API_URL overrides. Replaced four scattered
copies of the localhost fallback (api.ts, ChatPanel, TerminalPanel,
TelemetryChart) - the desktop app breaks without this, since its origin is
127.0.0.1:8000 itself.

**Receipts:** frozen binary booted standalone: every dashboard route 200,
all 9 templates loaded from the bundle, fresh DATA_ROOT scaffolded with
seeded config + empty db. CI (.github/workflows/desktop.yml) builds dmg
(macos-14) + msi (windows-2022) on v* tags. Local dmg note: Tauri's
bundle_dmg.sh drives Finder via AppleScript and fails headless; plain
`hdiutil create` produces the same artifact without the styled window.

**Orphan bug found at the gate:** quitting the app killed only PyInstaller's
bootloader; the real server survived and held :8000 forever. Fix: the shell
sets MANIFOLD_PARENT_WATCHDOG=1 and the backend self-terminates on stdin
EOF (its stdin is a pipe from the shell, so EOF = the shell died, however
it died). Opt-in via env so terminal runs never self-terminate. Retested:
launch -> serve -> quit -> zero processes, port released.

**Honest limits:** bundles are UNSIGNED until Apple Developer ($99/yr) /
Authenticode accounts exist - Gatekeeper/SmartScreen will warn; the
workflow has the hook points. No auto-updater until signing lands (unsigned
updates are unsafe). Windows build is CI-defined but untested on real
hardware. MCP stays a dev-checkout feature for now.

## 2026-07-12 — Sharing the desktop app: GitHub Releases on a version tag, not a committed binary

**Decided:** the `.dmg`/`.msi` are shared via a GitHub Release (a new
`release` job in `.github/workflows/desktop.yml`, gated on `refs/tags/v*`
and running after both platform builds), not by committing them into the
repo. Pushing a tag (`git tag v0.1.0 && git push origin v0.1.0`) makes CI
attach both installers to one Release, giving a stable public URL
(`/releases/latest`) that needs no GitHub login - unlike the existing
`upload-artifact` step, which is login-gated and expires in 90 days.

**Why not commit the binaries:** git tracks line diffs; a 40MB+ binary has
none, so every commit that touches it (and every future clone of the repo)
carries the full weight forever, with no way to shrink history later
short of a rewrite. Releases are the purpose-built mechanism - versioned,
downloadable, outside the tree that `git clone` pulls by default.

**Repo visibility check (2026-07-12):** confirmed `Somnora/Manifold-` is
already public, and confirmed no secret ever entered git history — `.env`,
`manifold.db`, `host_keys.json` are gitignored and were never tracked.
Sharing the repo link was already safe before this change.

## 2026-07-13 — Per-instance parallel dispatch (supersedes "one task at a time")

**Found at James's mock test pass.** Three compounding problems: (1) the
dispatcher awaited each job INLINE and refused to dispatch while anything
was running — so a server job (vllm-serve streams for its lifetime) froze
every other job forever, contradicting the documented serve+synthesize
pipeline; (2) with several GPUs there was no way to say which box a job
should run on; (3) the mock SSH process exited instantly for server jobs, so
vllm-serve went 'succeeded' in a second and chat/autopilot had no brain to
find — masking bug (1) in every demo and test.

**Decided:**
- Dispatch spawns each job as its own asyncio task (`_dispatching` map
  guards the queued->running gap and lets stop() cancel). Instances run
  their work independently.
- Per-instance concurrency rule: one BATCH task at a time (GPU contention),
  one SERVER at a time (its port), but server+batch coexist — that is the
  sanctioned pipeline. The 2026-07-11 "one task at a time" entry is
  superseded; its rationale (serialized batch work per GPU) survives as the
  per-instance batch rule.
- Manual jobs accept `target_instance_id` (Jobs page "Run on" picker);
  untargeted jobs take the first free non-auto-owned instance. Auto-managed
  jobs still bind only to their own launched box.
- Idle: a running task pins ITS OWN instance only — a job on box A no
  longer keeps an idle box B billing (previously any running task blocked
  ALL idle termination). Auto-owned instances stay lifecycle-governed.
- Mock fidelity: mock server processes (commands publishing ports) stay
  RUNNING until the connection closes (`MockSSHConnection.close()` now EOFs
  open streams so nothing hangs); and mock mode always forces its own
  registered ssh key — a real key name in config.yaml made every
  auto-manage launch fail in the packaged demo.

**Multi-GPU how-to:** raise `guardrails.max_concurrent_instances` (and mind
`max_hourly_spend_usd`) in config.yaml; the guard stays deliberate.

**Known mock-demo quirk (spec-correct):** the demo sidecar reports two
canned unpersisted files, so an auto-manage teardown parks at 'terminating'
with the reason on the job card — the safety hook doing exactly what
Prompt B specified (never force). Resolve from the instance card (sync /
terminate) and the job completes.

## 2026-07-13 — The local hub: external brains, approval gates, local terminal

**Context:** James's north star - "one synergetic system": local models,
frontier APIs, and GPU-served models all first-class drivers of Manifold,
plus a terminal on the local machine, plus approval-gated agent spending.

**Brains registry (brains.py).** One abstraction, three kinds:
`instance:` (served on a Manifold GPU, the original), `local:` (Ollama /
LM Studio on this machine, auto-detected by probing /v1/models on their
standard loopback ports), `api:` (Anthropic/OpenAI/Gemini via their
OpenAI-compatible endpoints; offered ONLY when the key env var is set, so
there is never a selectable-but-broken option). All three expose the same
chat interface (ExternalBrainClient duck-types ModelClient), so the agent
loop is brain-agnostic: Autopilot.start_run takes a client factory, and
the run's brain ref is stored in the existing brain_instance_id column
(strings like "local:ollama/llama3.1" - no schema migration).
**The safety model is deliberately unchanged by the brain:** same action
allowlist, same guards, same caps, same audit - a frontier model gets no
more power than a 4B local one.

**Approval gates.** Runs started with require_approval pause launch_gpu /
run_job / terminate_instance as a `pending` row in a new approvals table;
the agent loop polls until a human decision. Deny returns "DENIED by the
user" AS DATA (the model adapts - test-proven, and nothing executes);
approve falls through to the normal guarded execution; a timeout
(autopilot.approval_timeout_seconds, 600s) auto-denies so an unattended
run never spends. decide_approval uses a status='pending' WHERE guard, so
a double-click or race decides exactly once. Gated set choice: the three
actions that spend money or destroy state; reads stay free because an
approval prompt per get_job_status would make the feature unusable.

**Local terminal.** WS /local/terminal forks a login shell in a pty and
speaks the exact wire protocol of the instance terminal (one generalized
TerminalPanel drives both). Threat model: the backend is loopback-only,
but browsers allow cross-origin WebSockets that CORS middleware does NOT
cover - so the endpoint enforces a strict Origin allowlist (localhost /
127.0.0.1) before accepting, plus a config kill switch
(hub.local_terminal). POSIX-only for now; Windows says so instead of
half-working. Audited on open. Alternatives: no local terminal (but the
hub's whole point is one pane of glass), an allow-any-origin socket
(would let any website you visit run shell commands - rejected).

**Hub page.** The meeting point: local terminal, live brains list with
kind badges, pending approvals. Autopilot's picker now reads the same
/brains registry instead of probing instances itself.

## 2026-07-13 — Subscription brains via CLI delegation, not spoofed OAuth

**Asked:** OAuth login for frontier models instead of API keys.

**Decided:** `cli:` brains. The user logs into the provider's own CLI once
(claude / codex / gemini - each ships its own official OAuth flow), and
Manifold invokes that CLI as a subprocess per turn (CliBrainClient: argv
list, no shell, cwd = an empty scratch dir so an agentic CLI has nothing
to poke at, hard timeout, stderr surfaced with an "is it logged in?"
hint). Detection = executable on PATH; the registry offers what exists.
Invocations verified against the installed CLIs' actual flags: claude
`-p --output-format json` (.result), codex `exec --skip-git-repo-check
-s read-only --output-last-message <tmp>`, gemini `-p -o text`.

**Why not real OAuth:** the providers' subscription OAuth client ids
belong to their own apps; a third-party impersonating Claude Code's or
Codex's client id violates provider ToS and risks the user's ACCOUNT.
The sanctioned third-party programs (Anthropic's and OpenAI's "sign in
with your subscription") are preview/waitlist and require registering the
app for its own client id - noted as the future replacement. CLI
delegation gives the same UX today (log in once with the provider's own
flow, no API key, subscription billing) with zero ToS exposure and zero
token handling in Manifold.

**Unchanged:** the brain safety model. A CLI brain gets the same action
allowlist, guards, caps, approval gates, and audit as every other brain.

## 2026-07-13 — Unattended safety: per-action approvals, notifications, data rescue

Three asks, one theme: make a run that nobody is watching SAFE. Autopilot
already had guards; what it lacked was a way to be away from the keyboard
without either losing money or losing data.

### Approvals are now per-action, and the default gates launches only

**Decided:** `ApprovalPrefs{launch_gpu: true, run_job: false,
terminate_instance: false}` (preferences.py), overridable per run via
`approve_actions` on POST /autopilot/runs. The old boolean
`require_approval` still works (true = gate everything) and old runs still
read back correctly (`agent_runs.approval_policy` is additive; the boolean
column is kept as the derived "is anything gated" flag).

**Why launch-only, and why this is not timidity:** an approval nobody
answers AUTO-DENIES after `autopilot.approval_timeout_seconds`. So gating an
action means "if I am away from my desk, this action does not happen":

| gated action | what a no-answer denial costs |
|---|---|
| `launch_gpu` | nothing. No GPU starts, $0 spent. |
| `terminate_instance` | **the GPU keeps billing** while the approval rots. |
| `run_job` | a GPU you are already paying for sits idle. |

Gating a shutdown therefore burns money exactly when you are away — which is
when autopilot runs. It is off by default, the UI warns when you switch it
on, and `test_default_policy_does_not_gate_termination` exists so nobody
"helpfully" flips it later. The launch is the decision that needs a human;
the shutdown is the one that must not wait for one.

**Alternative rejected:** making an expired approval AUTO-APPROVE for
terminate (so the wallet is safe either way). Rejected: an approval gate
whose failure mode is "does it anyway" is not a gate. Better to not gate the
action than to pretend to.

### Notifications: a pause nobody hears about is a stall, not a safeguard

**Decided:** a `notifications` table + `NotificationCenter`, with five
independently-toggled kinds (approval_requested, job_succeeded, job_failed,
run_finished, data_transferred). Two channels: an in-app bell (always
recorded, so history survives) and a real OS notification (macOS
`osascript`, Linux `notify-send`) so it reaches you in another app — which
is the entire point. The OS sender is INJECTED (`notification_sender`), so
tests record instead of spraying the developer's Notification Center, and
mock mode is silent.

Every job completion in the dispatcher was funnelled through one
`_finish_task`, so no completion path — bad parameters, missing image, lost
SSH, container exit, auto-manage failure — can finish silently. That funnel
is the feature; the notification is just what hangs off it.

**Preferences live in SQLite, not config.yaml.** config.yaml is a file a
human edits, with comments and ordering; a UI that rewrote it would eat
both. So config.yaml supplies the DEFAULTS and the `preferences` table holds
what the user changed in Settings. `preferences_from_dict` ignores unknown
keys and clamps illegal enums, so neither a hand-edited YAML nor a hostile
PUT can produce an unstartable app.

### Termination now RESCUES data instead of refusing

**Changed a Phase 3 contract deliberately.** The safety hook used to REFUSE
to terminate while valuable files sat on the instance's ephemeral disk. That
is the right answer with a human watching and the wrong one at 3am: an
unattended run hits the 409, the GPU keeps billing, and nobody sees it. Each
caller had also reimplemented its own sync-then-force dance (the idle loop
did; the MCP agent had to be taught to).

`Orchestrator.terminate(force=False)` now: asks the sidecar what is on the
scratch disk → RESCUES it per the data-safety policy → and refuses only if
something could not be saved. `TerminationBlocked.files` therefore changed
meaning, from "files that exist" to "files still at risk", and it now carries
the report of what WAS saved. `force=true` is unchanged: the explicit burn-it.

The user's proposed menu was four options ("all files to local", "all to
filebase", "synthesized only to local", "synthesized only to filebase").
That is a cross-product of two independent questions, so it is modelled as
two:

- **WHERE**: `to_filesystem` (rsync to the Lambda volume — datacenter-local,
  so fast, free, and it covers the whole scratch dir at once) and/or
  `to_local` (SFTP down the managed connection to this machine, which costs
  real transfer time while the GPU bills, so it is off by default and
  budgeted by `max_local_gib`, smallest-file-first).
- **WHAT**: `scope: all | outputs` (outputs = files under `outputs/`, the
  deliverable convention — pull the results, leave the 40 GB checkpoint).

And the question the menu missed, which is the one that actually matters:
**what if a file cannot be saved?** `if_unsaveable: block | terminate`.
Default `block`: keep the instance alive with the data intact and ping the
user. Data loss is permanent; a billing hour is not. `terminate` is
available for people who mean it, and is recorded in the audit log
(`terminate_data_lost`) and the notification — never silent.

**Honest reporting is a requirement, not a nicety.** A rescue that quietly
drops files is worse than no rescue, because it lies. Anything skipped
(scope, budget, transfer failure) is reported with its reason and counted as
unsaved, which is what the block keys on. Downloads go to a `.part` file and
are renamed on completion, so an interrupted rescue cannot leave a truncated
file that looks saved. Paths come FROM the instance, so both the remote and
local sides are normalized and confined (`data_safety.remote_path` /
`local_path`) — a hostile sidecar cannot traverse out of the scratch root or
out of the rescue directory.

**The decisions are pure.** `data_safety.py` does no I/O: scope selection,
transfer budgeting, and path confinement are testable without an instance, an
SSH server, or a byte of network. The transport lives in the orchestrator,
which owns the connections.

## 2026-07-14 — Phase 38: nav consolidation + ambient burn rate

**Problem:** 8 top-level pages for this scope, with two overlapping pairs.
Hub and Autopilot both showed brains and both rendered ApprovalsPanel; Agent
Activity and History were both "what happened" pages (audit trail vs cost
ledger). And the hourly burn — the single most important number in the
product — was visible on exactly one page.

**Decided (frontend only, zero backend changes):**

- **Hub merged into Autopilot.** Brains and approvals live where runs start.
  The Hub's third feature, the local terminal, is a TOOL, not a PLACE: it
  became a bottom drawer toggled by the `>_` header button, available on
  every page. Once opened it stays MOUNTED and is only hidden with CSS, so
  closing the drawer does not kill the shell — navigate anywhere, reopen,
  and the session (history, cwd, running command) is where you left it.
- **Agent Activity merged into History as the "Activity" page** with
  Spend / Audit tabs. The audit table moved verbatim into
  components/AuditLog.tsx; deep link `/history?tab=audit`.
- **Old URLs keep working**: /hub and /agents are client redirect stubs
  (static export cannot do server redirects), so desktop-app bookmarks and
  doc links don't break.
- **BurnChip in the header** next to the bell on every page: sum of running
  instances' hourly rates, amber + pulsing when > $0, click-through to
  Instances where the terminate buttons are. Renders nothing while the
  backend is unreachable — an unknown must not display as a reassuring $0.

Nav went 8 -> 6: Instances · Jobs · Storage | Autopilot | Activity ·
Settings. Deliberately NOT touched: the Jobs page's density is earned (one
coherent workflow); Storage's region limitation is a separate problem.

## 2026-07-14 — Phase 39: power without training wheels

Four asks from live testing, one theme: advanced users (and their agents)
should never hit a wall that exists only for ceremony.

**Guardrail NUMBERS moved to Settings; the guards did not move.** The
concurrency/budget guards stay in orchestrator.request_launch (hard rule),
but the limits they enforce now read through the preference store:
Settings -> Spending guardrails, 0/blank = config.yaml default. Raising the
instance limit no longer needs a YAML edit + restart. Guard rejection
messages point at Settings instead of config.yaml.

**Filesystem is optional at launch.** filesystem="" launches a scratch-only
instance in ANY region with capacity - previously a region without one of
your filesystems was unlaunchable. Consequences fall out of existing
machinery, deliberately: jobs mounting {persistent} fail with a clear
reason; sync has nowhere to go, so the rescue reports sync_error and the
data-safety policy decides (default: block termination while unsaved files
exist; to_local download is the net). The launch form says all of this in
amber BEFORE the click. No new code path touches the guards.

**Custom job templates - the "skills" model.** User/agent-authored YAML in
custom-templates/ under the data dir, loaded alongside the bundled set into
ONE shared dict that reloads in place (dispatcher/autopilot/brains all see
new templates with no restart). Validated by the SAME parser and mount jail
as bundled templates: a custom template is a recipe, not an escape hatch
(test: a template mounting /etc is rejected with 422). User templates win
name collisions; deleting one restores the bundled original. Files, not DB
rows - portable, committable, backupable. Editor on the Jobs page; agents
get MCP save_template/delete_template. The design goal is agent-as-
scaffolding: prove a workflow with the agent once, save it, rerun it
forever as a form - no tokens, no re-explaining.

**run_command: SSH parity, audited.** The honest answer to "do agents get
the same tools as SSH?" used to be "no". Now the difference is visibility,
not capability: POST /instances/{id}/run (MCP run_command) runs one shell
command over the managed connection, hard-timeout (<=600s), output capped,
audited with exit code, idle-clock touched. Guards still bind everything.
The instruction to give agents stays: use the manifold tools, not ssh -
same power, but on the record.

Docs: codex + gemini MCP registration blocks and the parity section in
mcp-setup.md; new custom-templates.md authoring guide.

## 2026-07-14 — Phase 39 additions from the live test pass

**The dock generalized to all instance panels.** Chat, recent Files, and the
file Browser open in the dock (tabs or split, bottom or right) instead of
unrolling inside the instance card - one surface for everything
instance-scoped, and it survives page navigation. Multiple shells: a "+"
on any terminal tab duplicates it (fresh pty, numbered label), and a
"+ >_" button adds more Local Machine tabs. Local tab renamed
"Local Machine".

**Instance rename is a local overlay.** Lambda fixes an instance's name at
launch; instance_names in SQLite overlays it everywhere Manifold shows
names. Empty restores Lambda's. No Lambda API call involved.

**Unlimited autopilot steps: max_steps=0.** The unlimited toggle stores 0
and the loop switches to itertools.count - the run ends only via
done/cancel/failure. Deliberately NOT a bigger cap: the money is already
bounded by guards + approval gates + the wait cap + consecutive-failure
kill; the step cap only bounded TURNS, and for long unattended goals that
was the artificial wall. Finite runs keep the 50-step hard cap.

**Autopilot can author templates mid-run (save_template action).** Same
validated path as the Jobs page and MCP (one save_custom_template_text
helper in the app factory feeds all three), so the mount jail binds the
agent identically. What a run saves persists for the user - agent as
scaffolding, again.

**Template editor contrast bug:** the dark theme remaps the zinc scale, so
text-zinc-100 on bg-zinc-950 was ink-on-ink. Terminal-style editors now use
the terminal's own literal hex palette, not remapped tokens.

---

## 2026-07-14 — Phase 40: field hardening for slow real boots

From a field report by an agent orchestrator that ran the sprite-to-3D
workflow on real GPUs. Five backend fixes, all against the same failure:
large SXM4 instances take much longer to boot than the code assumed.

**Boot timeout 900s -> 2400s (config default AND config.yaml).** 15 minutes
cut off real launches that were still booting on Lambda's side; SXM4/large
multi-GPU boots were observed at 15-30+ min. 2400s (40 min) covers the worst
case with headroom. This is a ceiling, not a wait we always incur.

**The boot waiter now survives a backend restart (--reload).** The launch
pipeline runs in an in-memory asyncio task; a `--reload` restart (every
backend file save in dev) killed it mid-boot. The instance kept booting to
'active' on Lambda, but nothing dialed SSH or closed the launch record: it
hung in 'booting' forever while it billed. Fix: `resume_pending_launches()`
runs at startup (after adopt), finds every 'booting' launch, and either marks
it active (if adopt already reconnected the now-live instance) or spawns a
fresh wait-then-connect task. Fresh timeout window on resume is deliberate -
a restart must never SHORTEN a genuine boot, which was the whole bug.
Alternative (persist the coroutine / seed elapsed from launched_at) was
rejected: it risks instantly timing out an instance that is still booting,
reintroducing the failure.

**Server-side long-poll: wait_for_launch (MCP) / GET /launches/{id}/wait.**
An agent polling get_launch_status every few seconds burned ~40 round-trips
(and their tokens) per slow boot. `wait_until_settled` parks server-side up
to a capped timeout (<=300s/call) and returns when the launch settles. It
polls the DB, not the in-memory task, so it also serves resumed launches.
The cap keeps a single HTTP request from hanging forever; a still-booting
caller just calls again.

**Structured launch phase (launch_progress, pure).** Every launch record now
carries a stable `phase` (requesting_capacity | retrying_capacity |
waiting_for_active | ready | failed | terminated), a human `phase_detail`,
`settled`, and while booting a `boot_elapsed/timeout/remaining_seconds`
countdown. Replaces the empty connection_error a poller used to see mid-boot.
The dashboard's Pending-launch card renders the countdown with a note that a
long boot is normal, so a 40-min boot doesn't look frozen.

**Log progress-bar collapse (collapse_progress).** Tools redraw progress bars
with `\r`; captured by newline only, all the intermediate frames arrive glued
into one multi-KB line that a terminal never shows and that burns agent
tokens on read. We now store only the segment after the last `\r` (the
terminal-visible frame), at the single append_log chokepoint. Chose write-
time over a read-time clean=true flag: the raw frames have zero value stored,
and every reader stays clean without opting in.

**Not done: no forced fallback instance type.** The report suggested adding
gpu_1x_a100_sxm4 as a default fallback. Left fallback_instance_types empty:
substituting a different (pricier) type than the user asked for should be
their opt-in, not a shipped default. The config comment shows the example.

**wait_for_launch absorbs a backend restart mid-park (client-side retry).**
Field follow-up: a --reload restart during the long-poll dropped the socket
and the tool surfaced "backend unreachable" for a launch that was actually
fine (the backend resumes it on startup). The MCP tool now distinguishes
transport failure (`unreachable: true` from _call) from backend rejection,
reconnects, and keeps parking inside its own timeout window; if the backend
never answers it returns a calm structured `phase: backend_restarting`
record that says to call again. This retry is transport resilience in a
read-only poll, NOT client-side business logic - no guard is involved. Same
fix also raised the per-request socket timeout above the server park time
(the shared client's 60s default would have cut off a 120s park).

**Terminal sessions survive a page refresh (terminal_sessions.py).** The
dock already kept shells alive across navigation, but the WS handler OWNED
the pty/SSH process, so a refresh (the freeze-then-reload case) killed the
shell and any Claude session running in it. Now the process, its output
pump, and a ~200k-char scrollback buffer live in a TerminalSessionManager
keyed by a client-chosen session id; the dock persists its tabs/layout in
sessionStorage and reconnects with the same ids, so a refresh reattaches
every shell with scrollback replayed. Lifecycle: a bare socket drop
DETACHES (shell keeps running); the tab's x sends {"type":"close"} which
kills; the shell exiting ends it; a detached session is reaped after
hub.terminal_grace_seconds (default 900) so closed-for-good tabs don't
leak shells; backend shutdown kills all. sessionStorage (per-tab, dies
with it) was chosen over localStorage deliberately: refresh = restore,
closing the app = a fresh start, matching the requested scope. No ?session=
param keeps the old ephemeral contract for any other client. Security
posture unchanged: same origin allowlist, same loopback-only listen, the
session layer is transport glue below those checks.

**First-job GPU preflight (dispatcher._ensure_gpu_ready).** Field case: an
A100 SXM4 job dispatched 2.5 min after cloud-init finished died with "No
CUDA GPUs are available" and burned ~5 billed minutes. Cause: on SXM boxes
CUDA cannot initialize until nvidia-fabricmanager finishes starting -
minutes after boot - while nvidia-smi already looks healthy, so every
hand-check passes. The dispatcher now runs `nvidia-smi -q` before the FIRST
job on each instance and waits until the Fabric State line settles
(Completed / absent on PCIe boxes), bounded by
tasks.gpu_ready_timeout_seconds (180s) polling every 10s. Fail-open on
purpose: a probe error or timeout logs an honest line and dispatches anyway
- a wrong probe must never brick dispatch; pre-preflight behavior is the
floor. Readiness is cached per instance in memory only: a backend restart
re-probes once (seconds), which also re-covers an instance that was
mid-boot during the restart. Parsing lives in a pure gpu_readiness()
function tested against captured nvidia-smi output from both phases.

## 2026-07-15 — sdxl-generate uses python3; storage-browse errors made legible

Two field findings from dogfooding the templates on a real A10 (us-west-1),
both on the phase-40 field-hardening branch.

**sdxl-generate ran `python`, but its image only ships `python3`.** The
template's command was `... && exec python -c "$PYCODE" ...`. The
`huggingface/transformers-pytorch-gpu:latest` image has `/usr/bin/python3`
and no `python` symlink, so every run died with `exec: python: not found`
(exit 127) AFTER pulling the multi-GB image and running pip - real GPU
minutes for a guaranteed failure. Fixed to `python3`. Verified end-to-end on
the A10: two 1024x1024 PNGs written to the persistent filesystem, exit 0.
Only this template was affected - whisper-batch uses `pytorch/pytorch`
(has `python`, proven by the sprite-to-3d field run) and the python:3.11-slim
templates have both. **Alternative considered:** pin the image to a digest so
`:latest` cannot drift again. Deferred - the interpreter fix is the correct
minimal change, and a pinned tag has its own staleness cost (older CUDA); the
comment already flags `:latest` as a pin-later hot-path candidate.

**list_persistent_files crashed with "Expecting value: line 1 column 1".**
The S3 "Files" API keys (separate from the Lambda API key) were empty in
.env, so the storage factory raised ValueError; the `/storage/files` route
let that become a Starlette 500 *plain-text* page; and the MCP `_call` helper
ran `resp.json()` on that plain text, raising an opaque JSON-decode error
that surfaced to the agent. Hardened at both layers: `_storage_for` now
catches the credential ValueError and returns a clear 503 ("...credentials
are not configured in .env"), and `_call` wraps the JSON decode so ANY
non-JSON body (a 500 page, a proxy error) degrades to `{"error": <status /
body text>}` instead of crashing. The decode guard helps every tool, not
just this one. Underlying cause is config, not code: filling the S3 keys in
.env turns the persistent-file browser back on. **Why surface, not silence:**
a guiding LLM that gets "credentials are not configured" can tell the user
what to fix; "Expecting value: line 1 column 1" tells no one anything.

## 2026-07-15 — Launch-target discovery, actionable capacity failures, quieter pull logs

Repair pass on the friction found while dogfooding a launch over MCP: I
guessed a region with no A10 (5 failed attempts), then guessed one where the
user had no filesystem. The backend already knew both facts — capacity per
region (`regions_with_capacity` on each instance type) and region per
filesystem — but nothing put them together or exposed them to an agent.

**`launch_options(types, filesystems)` — a pure cross-reference.** Returns
launchable `{instance_type, region, filesystem}` targets Lambda can satisfy
NOW, ranked: co-located with EXISTING data first (a filesystem with bytes in
that region), then co-located with an empty filesystem, then scratch-only
(capacity but no filesystem there), cheaper first within each band; plus an
`unavailable` list of types with no capacity anywhere. Exposed as
`GET /launch-options` and the MCP tool `list_launch_options`, whose docstring
(and `launch_gpu`'s) tell an agent to call it FIRST and copy a target. A
launch needs type+region+filesystem to line up (types are capacity-gated per
region; filesystems are region-locked), so handing back only combinations
that already line up removes the blind guess. **Why a pure function + thin
route:** same pattern as `launch_progress` / `gpu_readiness` — the ranking is
unit-tested against the mock catalog with no I/O, and the route/tool are
one-liners. **Not changed:** `launch_gpu` still takes explicit args (a spend
action must not auto-pick); discovery informs the choice, it doesn't make it.
The dashboard already greys out impossible regions from `/instance-types`;
wiring a co-located "recommended" picker into the form is a possible
follow-up, not done here.

**Capacity exhaustion now names where to go.** The final "no capacity"
message used to end with "add fallback types in config.yaml" — useless to an
agent that can't edit YAML. `_capacity_hint` (best-effort; a catalog error
just yields no hint, never masks the failure) now appends the regions where
the requested types DO have capacity right now, e.g. "Available right now:
gpu_1x_a10 in us-west-2. Relaunch there ... or call list-launch-options".

**Docker pull churn dropped from stored job logs.** A `docker pull` in
captured (non-TTY) output emits one line per layer per state — dozens of
`<hash>: Waiting / Downloading / Pull complete` that buried the real job
output and burned agent tokens on every `get_job_logs`. `is_docker_pull_noise`
(pure, regex on the `<12-hex>: <verb>` shape) drops them in `append_log`. The
lines that carry signal — `Pulling from ...`, `Digest:`, `Status: Downloaded
...`, and all job output — are NOT matched, and the full docker output still
lands in the per-task log file archived on the instance. Chose drop-at-store
over a stateful collapser: stateless, testable, and the archived file is the
escape hatch if the raw pull is ever needed.

## 2026-07-15 — Keyless agent file browsing: SSH first, S3 only as fallback

The MCP `list_persistent_files` tool browsed ONLY through Lambda's S3 "Files"
API, so an account with no S3 keys in .env (a real user case: they don't have
and won't add them) could not browse persistent files from an agent at all —
even with a box up. But the dashboard's per-instance Files panel browses the
same files over the managed SSH connection through the sidecar, needing no
keys. The tool now uses that path first: if a connected instance mounts the
target filesystem, it browses via `/instances/{id}/files/list` (sidecar, local
-disk speed, no keys) and returns `{source, filesystem, root, path, entries}`;
only when nothing suitable is connected does it fall back to `/storage/files`
(S3, which CAN browse with no instance running but needs keys). When even that
fails for lack of keys, the error carries a `hint` pointing at the keyless
route. `prefix` stays filesystem-relative on both paths — the sidecar's
persistent root is `/lambda/nfs` (the filesystem's parent), so the tool
prepends the filesystem name to the sidecar path to match the S3 semantics.

**Why the tool, not the /storage/files route:** the route is a thin S3 shim
and routes hold no business logic (project rule); the tool is already the
place that composes multiple backend calls (it picks a filesystem, picks an
instance), and choosing WHICH existing guarded endpoint to hit keeps the MCP
client thin without importing backend internals. The dashboard Storage page
(the standalone no-instance browser) still needs S3 keys and now returns the
clean 503 added earlier; wiring its UI toward the per-instance panel when a
box is up is a possible follow-up.

## 2026-07-15 — Terminal freeze: stop forcing a reflow per output chunk

The in-dock terminal froze under output volume (Claude streaming, build logs)
and janked while resizing. All three causes were front-end, not the (sound)
backend session layer:

1. **Per-chunk scrollToBottom.** `ws.onmessage` did
   `term.write(data, () => term.scrollToBottom())` — a synchronous reflow on
   EVERY WebSocket frame, including on hidden tabs. Under a firehose that is
   hundreds of forced layouts a second, which pins the main thread. xterm
   already auto-scrolls on write when the viewport is at the bottom, so the
   callback was redundant; dropping it fixes the freeze AND lets a user scroll
   up to read without being yanked back down.
2. **Unthrottled fit.** The ResizeObserver ran `doFit` (a full `fit.fit()`
   reflow + a PTY resize send) on every animation frame during a resize.
   `doFit` now coalesces to one run per frame and skips the PTY resize unless
   the cols/rows grid actually changed — no more change_terminal_size spam.
3. **Unthrottled drag.** The dock resize handle called setHeight/setWidth on
   every pointermove, re-rendering the dock and firing every terminal's
   ResizeObserver each time. The drag now coalesces to one state update per
   animation frame.

4. **DOM renderer.** xterm's default renderer lays out every cell in the DOM.
   Added `@xterm/addon-webgl` (0.19.0, pairs with xterm 6.0), loaded after
   `term.open()` so it hooks the live renderer, to draw glyphs on the GPU —
   the throughput ceiling-raiser under heavy output. It degrades safely: the
   import is `.catch(() => null)` (a missing/blocked chunk never breaks the
   shell), construction is wrapped in try/catch (no usable WebGL context ->
   stay on the DOM renderer), and `onContextLoss` disposes the addon so a lost
   GPU context reverts to DOM instead of going blank.

## 2026-07-16 — Terminal flow control: the real fix for freeze-under-output

The earlier terminal-perf pass (dropping the per-chunk scrollToBottom reflow,
throttling fit, WebGL) helped but did not stop the freeze: with a full-screen
TUI (Claude Code) streaming, output outran xterm and its write buffer grew
without bound until the tab choked. Diagnosis confirmed by the user: JUST the
terminal froze (rest of the app responsive), under heavy output, not the dev
server / drive. So the missing piece was backpressure.

Watermark flow control end to end:
- The browser acks how many chars it has actually RENDERED (xterm's write
  callback is the "parsed" signal), batched ~8 KB to avoid a message per
  chunk, carrying no scrollToBottom so the reflow stays gone.
- TerminalSession tracks outstanding (sent - acked) chars and a `_writable`
  event: cleared at FLOW_HIGH_WATER (128 KB behind), set again at
  FLOW_LOW_WATER (16 KB). feed() records scrollback FIRST (a reattach always
  replays everything), then sends and accounts — only delivery is paced.
- Each pump calls await_writable() BEFORE reading more, so the pause lands at
  the source: the SSH channel window fills and the remote shell throttles; the
  local pty pump uses a bounded queue that, when full, stops reading the fd so
  the kernel pty buffer backpressures the local shell.
- await_writable() is bounded by FLOW_WAIT_TIMEOUT (5 s): a client that never
  acks (an old cached tab) degrades to unpaced output, never a stalled shell.
  attach/detach reset the accounting so a fresh or absent viewer starts clean.

Chose true backpressure over dropping/coalescing output: a TUI's escape
stream can't be dropped without corrupting the screen, so the producer must
be slowed, not the bytes thinned.

## 2026-07-16 — Rolling-tag drift: surface it, don't force a pin

sdxl-generate broke because its `:latest` base silently dropped the `python`
symlink — image drift, not an authoring error. Several templates ride
floating tags (vllm/sglang `:latest`, axolotl `main-latest`), so the same
class of failure can recur and only shows up after a job burns GPU minutes.

`floating_tag_warning(image)` (pure) flags any unpinned tag: a tag counts as
PINNED when it is a @sha256 digest or contains a digit (a version, e.g.
2.4.0-cuda12.4 or 5.5.0-tf2); a digit-less tag (latest, main, nightly) or no
tag at all floats. It parses the ref carefully so a registry:port on the host
is not mistaken for a tag. The result rides a new non-fatal `warnings` field
on JobTemplate, surfaced three ways: logged at load, returned by
`to_api()` (so `/templates` and MCP `list_templates` carry it), and shown as
an amber advisory under the Jobs-page template picker.

**Surface, not pin:** hard-pinning every image to a digest trades drift for
staleness — a frozen base misses CUDA/security fixes and falls out of step
with the packages a template pip-installs at start — so it stays the author's
call. As a recovery breadcrumb, sdxl-generate records the digest of the image
we VERIFIED on a real A10 (2026-07-15) in a comment, so if a future pull
breaks, pinning to that digest restores a known-good state immediately.

## 2026-07-16 — File-navigator delete on root-owned job outputs

Found while cleaning up the whisper-batch test: job containers write outputs
as root (uid 0) into root-owned directories on the NFS, but the sidecar runs
as `User=ubuntu` (cloud_init.py), so its `/fs/delete` (the dashboard file
navigator's delete) hit "permission denied" on exactly the files a user wants
to clean up — checkpoints, outputs, caches. Silent, confusing break.

Fix: `fs_delete` tries the normal unprivileged remove first (least privilege
for ubuntu-owned files), and only on PermissionError falls back to
`_privileged_remove` — `sudo -n rm -rf -- <path>`. The path is the same
jail-resolved absolute path the handler already validated, passed as a single
argv (no shell) with `--` to stop option parsing, so the escalation stays
confined to the sanctioned roots. `sudo -n` (non-interactive) relies on the
instance's passwordless sudo (Lambda's default, already used by run_command);
if sudo is missing or refuses, the user gets a clear 500, never a hang.

Chose sudo-on-demand over running the whole sidecar as root (keeps least
privilege for everything else) and over running job containers as the host
user (which would break the many templates that need root in-container for
pip/apt and /root/.cache). Ships with the sidecar at launch, so it applies to
newly launched instances.

## 2026-07-16 — "Directory not empty" really means "a job still has it open"

Found live while cleaning the vllm test's HF cache: deleting a directory a
RUNNING job holds open fails on NFS with `rm: cannot remove '.../xet/logs':
Directory not empty`. NFS turns "unlink a file another process still has
open" into a hidden .nfsXXXX placeholder, so the parent then refuses — an
error that reads like a bug rather than "stop the job first".

`_busy_hint()` recognizes that shape (not empty / resource busy / .nfs) and
fs_delete returns 409 (a conflict, retryable) saying what is actually wrong
and what to do, instead of surfacing the raw rm text. Applied on BOTH paths:
the privileged retry and the plain remove — the latter raises OSError, not
PermissionError, so it would otherwise have escaped as a generic 500.

The raw detail is still appended in parens: the hint explains, it never hides
what the OS said.

## 2026-07-16 — Terminal still froze: show the renderer, fix the flow-control valve

The freeze survived the flow-control fix (confirmed with a restarted backend
and a hard-refreshed tab, so the fix WAS live). Two problems, both mine:

**1. The safety valve defeated the mechanism.** `await_writable()` timed out
after 5s and resumed sending. That valve exists for a client that CANNOT ack
(an old tab predating flow control) — but a browser choking on render also
stops acking, so the valve fired exactly when the pause was needed, and the
backend resumed flooding mid-choke. Now the budget depends on evidence: a
client that has NEVER acked gets FLOW_WAIT_TIMEOUT (5s, then stream unpaced —
no stall); a client that HAS acked demonstrably speaks the protocol and is
merely busy, so it gets FLOW_BUSY_TIMEOUT (60s), long enough for a real
render backlog. The long bound still exists only so a browser that dies
without closing its socket cannot wedge the shell forever; a timeout there
now logs a warning instead of passing silently. attach() resets the ack count
because a new viewer's protocol support is unknown again.

**2. A silent fallback hid the likeliest cause.** WebGL init was wrapped in a
bare `except`/`.catch(() => null)`, so if the GPU renderer never took (no
context, blocklisted GPU, too many live contexts across dock tabs), the panel
quietly ran xterm's much slower DOM renderer — indistinguishable from "the
fix didn't work". The active renderer is now state, shown in the panel header
(`webgl` grey / `dom` amber) with the reason logged to the console. Version
pairing was checked and is correct (xterm 6.0 / fit 0.11 / webgl 0.19), so
this is instrumentation to END the guessing, not a suspected mismatch.

Lesson: an error path that swallows its reason turns one bug into two.

## 2026-07-16 — The terminal glitch was a resize dedup that never sent

Symptom: typed text wrapped back over the start of its own line, the input
box kept stale text, and stretching the dock ("jiggling") fixed it. Not the
renderer: it reproduced identically with ?renderer=dom, which exonerated
WebGL after the header confirmed webgl was live.

Cause, introduced by my own resize-throttling pass: doFit updated
lastCols/lastRows BEFORE checking that the socket was open. The first fit
runs while the WebSocket is still CONNECTING (ResizeObserver fires on
observe), so it recorded the size and skipped the send; when ws.onopen ran
doFit again, the dims matched lastCols/lastRows and it returned early. The
resize was therefore NEVER sent, leaving the pty at its 80x24 default while
the view was much wider. The app wrapped at column 80 and overwrote its own
line; any real resize sent a fresh size and resynced it, which is exactly why
jiggling "fixed" it.

Fix: lastCols/lastRows mean "the size the pty has actually been TOLD", so
they are only updated on a successful send - the readyState check now comes
BEFORE the dedup. Lesson: a cache of "what the peer knows" must never be
written on a path that did not tell the peer.

## 2026-07-17 — Restart-proof jobs: detached containers + task re-adoption

Live hardening pass found the worst backend bug yet: a backend restart
(--reload on every file save) mid-job first ORPHANED the task (logs frozen,
'running' forever), and on the second live test actually KILLED the
container (exit 141, SIGPIPE): the docker client piped into the SSH channel,
so the channel's death took the job with it.

Fix, two layers:
- wrap_remote_command now runs the container DETACHED (nohup, output to the
  persistent task log, never the SSH pipe) and writes its exit code to
  task-logs/<id>.exit; the streaming session just tails the log and waits
  for the exit file. Any session death only kills the tail. nohup over
  setsid because macOS has no setsid and the wrapper tests execute in a
  real shell.
- Dispatcher._readopt_running_tasks() (startup): every 'running' task is
  re-adopted; poll the exit file (fallbacks: docker inspect for old-wrap
  containers, honest 'result unknown' if both are gone) and finish with the
  real code. Verified live: restart at tick 12/60, container survived all
  60 ticks, task landed succeeded/exit 0.

Also verified live in the same pass: idle termination fired at exactly the
configured limit and its rescue synced 22 MB of planted valuable files to
ephemeral-backup/ before terminating (audit: idle_termination ->
sync_ephemeral -> data_rescue), and the auto-manage lifecycle ran
launch -> run -> sync -> terminate with zero human input.

## 2026-07-17 — Terminal UX pass: lost cursor, Shift+Enter, font size, overflow

Four issues from field use inside the dock terminal (screenshots in the
user's Mani-Terminal-Bugs folder):

- **Typing over the current line / lost cursor.** Output arriving while the
  viewport was scrolled up left the user typing "blind" below the fold;
  typing now snaps the view to the cursor (term.scrollToBottom in onData,
  once per keystroke, cheap), and a full term.refresh follows every real
  grid change: the manual "jiggle the handle" fix, automated.
- **Shift+Enter sends instead of newline.** Terminals cannot distinguish
  Shift+Enter from Enter on the wire, so the key handler sends
  backslash+CR: the escaped-newline form the Claude CLI understands, and
  plain line continuation in every shell.
- **Font size.** Cmd/Ctrl +/-/0 while the terminal is focused (8-24px,
  persisted in localStorage, refit + PTY resize after each change).
- **Instance-card buttons flying off the card.** When the action row
  overflows, the four dock buttons collapse into a ">>" menu (Terminate
  always stays visible). Hysteresis - remember the width the full row
  needed, expand only when it is back - prevents collapse/expand flicker.

## 2026-07-17 — Second GPU boot race: container runtime, not the host

Gamemaker field pass: a job dispatched ~100s after active died with "No CUDA
GPUs are available" DESPITE the fabric-manager preflight - host nvidia-smi
was fine; the NVIDIA container toolkit wasn't serving GPUs yet. Two layers:

- GPU_PROBE_COMMAND now also runs `nvidia-container-cli info` (the library
  docker's --gpus path uses), guarded by `command -v` so a box without the
  toolkit stays fail-open.
- Last resort: a container that exits nonzero with a CUDA-race signature
  ("No CUDA GPUs are available", "could not select device driver", ...) is
  retried ONCE after re-running the readiness gate. Ordinary failures are
  never retried (exit code preserved).

Also from that pass: the no-S3-keys 503 for /storage/files now teaches the
keyless route (instance Files panel / list_persistent_files over SSH), so
"no instance = blind filesystem" at least explains itself.

## 2026-07-17 — Capacity watches: full region map, and the notification that wasn't

Field QA on the watches panel found two real problems and a research answer:

**The region picker showed ~5 regions.** It was built from regions with
CURRENT capacity (plus filesystem regions) - exactly backwards for a watch,
whose point is a region with no capacity right now. It now offers the full
region universe from /regions, annotated per selected GPU with "has capacity
now". REGION_NAMES gained the international regions from the console picker
(Germany, Israel, India, Osaka, Tokyo, Sydney); NA_REGIONS renamed
KNOWN_REGIONS to match.

**A watch without auto-launch notified nobody.** The dispatcher's
on_capacity_available hook existed but was never wired to anything, so
capacity flipped the card to "available" silently. _check_watches now posts
a real notification (new kind: capacity_available, togglable in Settings,
default on) saying whether it auto-launched or the user should hurry.

**"Which regions can ever carry which GPU?"** Researched: Lambda publishes
no static per-type region roster - even their status page labels regions
inconsistently - and the API only reports CURRENT capacity per type. So we
deliberately do NOT hardcode a matrix (a guess presented as fact); the
picker says what is true now and the form copy says a watch in a region
that never carries the type will never fire.

Known flake noted: test_full_task_and_idle_lifecycle intermittently fails
under full-suite load only (timing); passes in isolation every time.

## 2026-07-17 — Cancel any job (servers included) + stale-default migration

Two gaps found while running the distill loop live:

**Cancel was auto-manage-only.** /tasks/{id}/cancel rejected manual jobs, so
a vllm-serve started from the Jobs page could not be stopped through
Manifold at all - the distill guide's own serve-then-train flow needed a
hand-rolled `docker stop` over SSH. dispatcher.cancel_task now covers every
pre-terminal state: queued settles as cancelled; running gets its container
stopped on the instance (`docker rm -f`, with a bracket-trick pkill for jobs
still in image-pull where no container exists yet); auto-managed pre-run
routes to the existing guarded teardown, and a running auto-managed job's
lifecycle sees the settle and proceeds to sync + terminate on its own. The
completion funnel labels a requested stop "cancelled by user" (no failure
ping) instead of a baffling "container exited 137". Jobs-page button now
shows Stop on running jobs.

**Shipped-default fixes never reached existing installs.** The packaged app
seeds DATA_ROOT/config.yaml once and never overwrites it (user-owned), so
the 900->2400 boot-timeout fix silently did not apply to the desktop app -
found live when a distill launch ran under a 900s window that a slow SXM
boot could overrun. CONFIG_MIGRATIONS rewrites a value ONLY while it still
exactly equals the old shipped default (a user-chosen value never matches),
via line-level regex so comments survive; applied and persisted in
load_settings with a log line per migration. Alternative considered: a
defaults-overlay (load bundled config underneath the user file) - rejected
because the seeded file is a full copy, so every key would read as a user
choice and nothing would ever migrate.

**Instance adoption runs on a sweep, not just at startup.** An instance
launched outside Manifold (Lambda console, a raw API script, an agent with
its own credentials) appeared in Running Instances - the list comes from
Lambda's API - but had no managed SSH connection, so Files, model chat, and
jobs were all dead for it until the backend restarted. Found live when an
agent drove a launch with curl and then sat stuck. The dispatcher now calls
adopt_running_instances every launch.adopt_poll_seconds (default 30, 0
disables); the call already skips tracked ids, so steady state is one
list_instances per tick. Mid-session adoptions audit as "instance_adopted"
(reconnect_on_startup stays what it says). Alternative considered: a manual
Connect button on the instance card - rejected because the user cannot know
a connection is missing before clicking around a dead Files panel, which is
exactly how this was found.

**Adopted external instances default to keep-alive.** The adoption sweep
made externally-launched boxes fully usable (Files/chat/jobs) - and thereby
put them on the idle termination clock, where they are guaranteed to look
idle: their owner's activity happens over their own SSH, which the idle
tracker cannot see. Found live 25 minutes before Manifold would have
rescued-and-terminated an agent's box mid-extraction. Rule: no launch row
(Manifold did not launch it) -> keep-alive defaults ON at adoption, audited,
visible on the instance card, user can switch it off; the default applies
once per instance id so that choice is never overridden by the next sweep
tick. A backend restart re-applies the default (errs toward keeping an
externally-owned box alive; the cost of a wrong guess is a few $/hr, the
cost of the other wrong guess is someone's running job). Alternative
considered: exempting external instances from the idle loop entirely -
rejected because it removes the user's ability to opt a forgotten external
box INTO cost protection.

**GPU telemetry falls back to nvidia-smi over SSH.** The telemetry chart
and sampling loop rode the sidecar exclusively - which only exists on
instances Manifold launched, because OUR cloud-init installs it. Adopted
external boxes therefore showed "telemetry unavailable" forever. Now the
sidecar is tried first (richer, cheaper, streaming), and when it raises,
metrics come from nvidia-smi --query-gpu over the managed SSH connection
in the same payload shape (marked source: "ssh"), in all three consumers:
the 30s sampling loop, GET /metrics, and the chart's WS relay (3s poll).
Alternative considered: installing the sidecar onto adopted boxes over
SSH - rejected for now because mutating a machine Manifold does not own
is a bigger decision than reading nvidia-smi from it.

**Model-fit preflight estimates from the name, not the weights.** The
Jobs page now warns before launch when a model's weights plausibly exceed
the chosen GPU's VRAM (born from a 27B GPTQ-Int4 checkpoint OOMing a
24 GB A10 after the full boot + download tax was paid). Parameter count
and quantization are parsed from the model id (27B, 8x7B, GPTQ/AWQ/Int4,
fp8, q4...), VRAM from the instance type; verdict tiers fits / tight
(weights above 70% of VRAM leave little KV-cache room) / no (above 92%).
Advisory only, never blocks, and the copy says it was estimated from the
name. Alternative considered: querying the HF API for real safetensors
sizes - rejected for v1 because it adds a network dependency and auth
surface to a pure function, and the name heuristic catches the whole
class of mistake this exists to catch; unknown names simply say nothing.

**Agent onboarding is a served document, not tribal knowledge.** An agent
with every Manifold MCP tool available still drove the raw Lambda API and
lost a night to self-inflicted terminations, because nothing taught it the
product. docs/manifold-skill.md is the playbook (recipes + rules), served
at /skill, bundled into the frozen backend, exposed as the MCP get_skill
tool, and the MCP server instructions tell agents to read it first. One
source file, four delivery paths, so it cannot drift.

**CLI brain detection searches well-known dirs, not just PATH.** Finder
launches give a macOS app launchd's bare PATH, so shutil.which found no
frontier CLI and the packaged app showed "No brains found" to a user
logged into all three. Detection falls back to /opt/homebrew/bin,
/usr/local/bin, ~/.local/bin, ~/.npm-global/bin, ~/.bun/bin, ~/bin.
Invocation already used the resolved absolute path. Alternative
considered: spawning a login shell to read the user's real PATH -
rejected as slower, shell-dependent, and a bigger surface than a static
list of the six places these CLIs actually install to.

**MCP presence is shown as recent activity, not a connection.** The MCP
bridge is a stateless HTTP thin client, so a "connected" badge would be
a lie waiting to happen. Every MCP call already lands in the audit log
with actor "mcp"; the header chip derives from the newest such row: teal
within 5 minutes (an agent is working), grey within the hour, hidden
after that. Honest, zero new state, click-through to Activity.

**vllm-serve enables tool calling by default.** Agent frameworks
(pydantic-ai, OpenAI SDK tool use) request structured output via tool
calls, and vLLM 400s every such request unless started with
--enable-auto-tool-choice and a --tool-call-parser. Found by a field
agent who lost a debugging round to it. The template now passes both,
parser defaulting to hermes (matches the Qwen/Hermes models our presets
serve); tool_call_parser is a template parameter for mistral/llama3_json
families. Always-on is safe: the parser only interprets tool-call
markup, plain chat is untouched.

**Terminal quality pass: the three real defects behind "glitchy".**
(1) Shift+Return never worked: xterm consults the custom key handler for
keydown, keypress AND keyup, and the handler only blocked keydown - so
xterm's keypress path sent a plain Enter right behind our escaped
newline, submitting anyway. Owned combos now return false for every
phase. (2) WebGL contexts are scarce (WebKit caps them per page, evicts
the oldest) and the dock keeps every tab mounted - one context per
HIDDEN tab is how the visible terminal got evicted and silently fell to
the slow DOM renderer, which under a TUI repaint load reads as glitchy /
typing over itself. WebGL is now acquired on visibility and released on
hide (IntersectionObserver), with re-acquire after context loss instead
of permanent fallback. (3) xterm's default width tables are Unicode 6;
the spinners and glyphs Claude Code draws get the wrong cell width, so
the app and terminal disagree about the cursor column - unicode11 addon
fixes the tables. Also: macOptionIsMeta (Option+Enter newline,
Option+arrow word jumps), Cmd+K clear, shortcuts on the header tooltip.

**Filesystem creation in-app; deletion deliberately not.** Lambda's API
supports POST /filesystems (create is free; storage bills by GB-month
used), so the Storage page and MCP create_filesystem let a filebase be
created in any known region without the Lambda console - the missing
step when capacity appears in a region with no storage. Deletion stays
console-only for now: it destroys data, and doing it right in Manifold
means wiring the data-safety policy (what is on it, what would be lost)
first. Note the API quirk: list is GET /file-systems, create is POST
/filesystems.

**No in-app credits balance: Lambda has no billing API.** Verified
against the Cloud API docs: no endpoint exposes credits, invoices, or
balance; the console (Settings > Billing) is the only surface. Settings
now says exactly that and deep-links it, instead of showing a number we
cannot actually know (data honesty over decoration).

**Model presets follow Lambda's per-model benchmark pages.** Tiers for
the big MoE presets now cite lambda.ai/inference-models/<repo>,
constrained to instance types that exist ON-DEMAND (there is no 4x B200
type, so Hy3 maps to 8x H100). Wording preempts the HGX misread: "1x
NVIDIA HGX B200" on those pages is one 8-GPU SYSTEM (--tp 8), not one
card. Added (all verified ungated on HF 2026-07-17): Carbon-3B (A10),
LFM2.5-8B-A1B (A100), Nemotron-3-Ultra NVFP4 and Step-3.7-Flash (8x
H100), MiniMax-M3, Kimi-K2.6, Kimi-K2.7-Code (8x B200). DeepSeek-V4-Pro
deliberately excluded: Lambda serves it with data+expert parallelism,
which vllm-serve (tensor parallel only) cannot express; a custom
template is the path for it.

**"Open in terminal" wires a local shell to a served model via env, not
config files.** A running serve job's card opens a Local Machine dock tab
whose shell is spawned with OPENAI_BASE_URL/OPENAI_API_BASE pointed at
the OpenAI proxy, OPENAI_API_KEY set (proxy key or a placeholder), and
MANIFOLD_MODEL naming the model - so any OpenAI-compatible CLI started
there (aider, opencode, ...) talks to the user's own GPU with zero
setup. The client passes only ?model=<id>; the backend composes the env
itself (values land in the child's environment, never in a shell
command), and a banner recorded in scrollback explains the wiring.
Alternative considered: writing CLI-specific config files - rejected
because env vars are the one interface every OpenAI-compatible tool
already honors.

## 2026-07-17 — Serve readiness on the jobs card (model loading vs ready)

**The jobs card shows model-loading vs model-ready, and gates "Open in
terminal" on it.** A serve job goes "running" the moment its container
starts, but the OpenAI API does not answer until the weights finish
downloading and loading - minutes later for a large model. The shipped
"Open in terminal" button therefore had a known papercut: click it too
early and the CLI errors on connect, with no way to tell "still loading"
from "broken". The card now polls the existing
GET /instances/{id}/model every 5s (the same signal the chat panel uses;
dispatcher.model_ready caches the /v1/models probe at 3s while loading,
30s once ready, so the poll is cheap), shows an amber "model loading" or
green "model ready" chip, and disables the terminal button until the
probe answers. No new backend surface: the readiness verdict already
existed for chat and the autopilot; this only surfaces it a second place.

Keyed to the card, not just the instance: the endpoint reports the ONE
serving task per instance (ports are unique per box), so the chip trusts
its verdict only when the returned task_id equals this card's task id -
otherwise a second card would inherit a neighbour's "ready". A test now
locks that task_id into the serving response, since the UI depends on it.
Alternative considered: keep the button always enabled and let the CLI
fail loudly - rejected because the whole point of the button is
zero-setup, and a connect error on first use reads as "Manifold is
broken", not "the model is still warming up".

## 2026-07-17 — lora-merge template: the missing rung in the distill loop

**A first-class lora-merge template replaces the "hand-roll a peft
script" hand-wave.** distill-your-own-model.md step 5 told the user to
merge the LoRA adapter with a bespoke script-run job "and ask the chat
to queue it" - the one manual break in an otherwise one-click pipeline
(synthesize -> finetune -> merge -> serve). lora-merge folds an adapter
from outputs/ into its base weights and writes a standalone HF model to
models/. It is base-model-agnostic: the base repo is read from the
adapter's own adapter_config.json, so a plain axolotl-finetune output
needs only its directory name (base_model is an optional override).

**Merge via peft, not axolotl's own merge_lora.** Alternative
considered: `axolotl.cli.merge_lora <config>`, which reuses the finetune
config. Rejected because it only works for adapters axolotl produced and
needs the exact training config still present and consistent; the peft
path (AutoModelForCausalLM + PeftModel.merge_and_unload) merges ANY LoRA
adapter and derives the base from the adapter itself. Reuses the axolotl
image (torch/transformers/peft already there and already cached on the
box that just finetuned), so no fresh multi-GB pull.

**Injection-safe like script-run.** The merge program rides an env var
(MERGE_PY) and the user params arrive as POSITIONAL args ($1..$3) ->
python argv, never interpolated into the program text; render_docker_command
shlex-quotes every substituted value. Added to the env-script quoting
regression (test_template_quoting.py) so it can't silently regress to the
host-expands-to-empty no-op.

**vllm-serve now mounts models/ read-only.** A merged model is useless if
it cannot be served, and vllm-serve previously mounted only the HF cache.
It now also mounts {persistent}/models -> /data/models (read-only;
serving never writes), so a merged model is served by path with
model_id=/data/models/<name>. This makes the distill doc's long-standing
claim ("vllm-serve accepts a local HF-format model path") literally true.
A test asserts both templates agree on that shared mount.

## 2026-07-17 — MCP from the installed app: the binary doubles as the bridge

**`manifold-backend --mcp` runs the MCP stdio bridge instead of the
server.** MCP was a dev-checkout feature (uv run manifold-mcp), which
made "agents can drive Manifold" false for anyone who only has the .dmg.
The frozen sidecar binary now dispatches on argv: `--mcp` imports
app.mcp_server and speaks MCP on stdio, bridging to whatever backend
listens on MANIFOLD_PORT (normally the running app). Registration is one
line pointing at Manifold.app/Contents/MacOS/manifold-backend. Same
HTTP-only thin client, same guards, same audit trail - only the way it
is started changed. Alternative considered: a second frozen binary just
for MCP - rejected because the bundle already carries every dependency
(mcp is a main requirement), and one binary with an argv switch cannot
drift out of sync with itself.

**In --mcp mode, stdin/stdout are the protocol channel.** Two desktop
behaviors are suppressed there, by construction (the --mcp branch returns
before them): the parent watchdog (it reads stdin and would eat protocol
frames) and the startup banner (a stray stdout line breaks the client's
JSON-RPC parse). MANIFOLD_API_URL defaults to the app's own host:port
but an explicit value is never overridden (bridging to a remote/dev
backend stays possible). Verified against the actual frozen binary: real
stdio handshake, 20 tools listed, and a live list_instances round-trip
through the running backend.

**sglang-serve now mounts models/ read-only (parity papercut).** Found
during the live lora-merge verification: vllm-serve got the models/
mount in phase-53, so a merged model served by path worked there but
silently could not resolve on sglang-serve. Both engines now carry the
identical mount and the distill-loop test asserts parity for both.

## 2026-07-17 — Per-job actual cost: close the estimate feedback loop

**Finished jobs show what they actually cost.** The pre-launch estimate
already learns (median of past runtimes per template+GPU pair), but the
user never saw a job's real cost afterwards, so the loop never closed
visibly and estimate trust had nothing to stand on. GET /tasks now
annotates every finished task with runtime_seconds and
actual_cost_cents (wall time at the hourly rate of the launch its
instance came from, LEFT JOIN on launches), and the Jobs card shows
"12m . $0.26" next to the exit code. Computed at read time from
existing rows - no schema change, and history that predates this
feature gets costs retroactively.

**Attribution choice: wall time at the instance rate, per job.** On a
shared instance three jobs can overlap, so summed per-job costs can
exceed the instance bill. Accepted: the question each reading answers
is "what did holding the GPU for this job cost", which is also exactly
the quantity the pre-launch estimate predicts - comparability wins.
Tasks on adopted instances (no launch row, unknown rate) show runtime
but a null cost: unknown stays unknown rather than guessed, same
honesty rule as the billing page.

## 2026-07-17 — Capacity-queued jobs: scarcity parks, it never fails

**An auto-manage job queued against a full region waits instead of
failing.** The old behavior burned the launch retries into the capacity
wall and failed the job - the opposite of fire-and-forget. Two changes,
both in the dispatcher and both riding existing machinery:

1. A capacity PRE-CHECK before request_launch: the catalog snapshot
   (cached at watches.poll_seconds cadence so parked jobs never hammer
   the rate-limited API on the 5s auto-manage tick) parks the job in
   'waiting' with an honest detail line and one notification (the
   capacity_available kind - same toggle as capacity watches). The
   waiting state already re-enters _auto_launch each tick, so the job
   launches on the first tick after the snapshot shows capacity, then
   runs -> syncs -> terminates exactly as before.
2. A lost race re-parks: the catalog can lag reality, so a launch that
   exhausts its attempts on capacity errors ("No capacity" in the launch
   error - the contract test_capacity_wait locks) transitions back to
   waiting instead of failing, with that (gpu, region) pair denied until
   the next snapshot refresh so it does not thrash. Re-parking is quiet;
   only the first park notifies.

Unknown fails open: a catalog outage returns UNKNOWN and the job
proceeds to the real launch path, so a flaky catalog can never park work
forever. Cancel works while parked (zero launch attempts, zero spend).
Alternative considered: wiring parked jobs to the capacity-watch rows -
rejected because the job queue IS already a poll loop; a second wake
path adds coupling without adding responsiveness beyond the same poll
cadence. Scope note: Autopilot runs were left out deliberately - the
agent loop is interactive (a brain waiting on a launch that may come
hours later holds a conversation open); the agent can already queue an
auto-manage job, which now waits correctly.

## 2026-07-17 — Mock isolation: fixture state can never touch live state

Root cause of the day's worst incident: a mock backend started for README
screenshots on the shared port swapped fixture data under a live agent
session mid-launch, and because mock shared the real SQLite file, the
session's in-flight launch was reconciled against a catalog that had
never heard of it and marked terminated. The agent detected it only by
noticing a TEST-NET IP (192.0.2.10). Three guarantees now:

1. **Mock refuses to start over live state.** With launches in a
   non-settled status (launching/retrying/booting/active) in the REAL
   database, MANIFOLD_MOCK=1 exits with the launch ids and a plain
   explanation. MANIFOLD_MOCK_FORCE=1 overrides for the intentional
   case. The check reads the real db strictly read-only (sqlite
   mode=ro URI), tolerant of a missing file or schema.
2. **Mock gets its own database** (manifold-mock.db next to the real
   one): even when it runs, fixture state cannot read or rewrite real
   rows, so a real launch row can never again be "terminated" on paper
   by a demo backend.
3. **Fixture data is self-identifying.** /instances, /filesystems, and
   /launch-options now carry "mock": true (health and /settings already
   did, which only the dashboard banner used), and the MCP server
   instructions tell agents to report demo mode instead of acting on it
   as production state.

Alternative considered: a different default port for mock mode -
rejected because the dashboard and MCP bridge target one port by
convention, and the failure was state substitution, not port collision;
isolating the state removes the harm regardless of port.

## 2026-07-18 — MCP transfers and waits fit inside the client's timeout

Two reliability items from the Game Admin report (2026-07-17): tool
calls were dying at the MCP client's ~60s request timeout while the
underlying work succeeded server-side.

**download_file is resumable, in bounded chunks.** A 127MB batch output
required manual split -b 30m / reassemble on the instance. The download
route now serves byte ranges (offset/max_bytes, X-File-Size header, 416
when the offset outruns the file - i.e. the remote changed) via a seek
on the SFTP handle, and the MCP tool fetches 16MB chunks into
<local_path>.part, returning complete=false with progress before the
~60s client timeout can fire. Calling again with the same arguments
resumes from the .part size; a 416 restarts from zero (remote file was
regenerated); on completion the .part is renamed into place. The whole
transfer is restart-proof at every layer that can time out.

**wait_for_launch and run_command self-limit to 50s.** The old
wait_for_launch defaulted to 120s (cap 300) - guaranteed to outlive the
client timeout it cannot see, surfacing as MCP error -32001 on every
slow boot even though the launch was fine. Each call now parks at most
50s server-side and returns settled=false with boot progress: the
"still booting, call again" answer IS the poll token, and the docstring
says so. run_command gets the same 50s cap with explicit guidance:
longer work belongs in run_job or a detached nohup + follow-up check.
Alternative considered: raising the client's own timeout - not ours to
control; the server fitting inside the contract works with every client.

## 2026-07-18 — Worklog: cross-agent memory as a markdown file

**Every settled job and autopilot run writes one markdown entry.** The
platform vision item: work done through Manifold (including by local
models) should land "in the same basket" as work done with Claude or
Codex, so the next session - any agent - knows what already happened.
The canonical worklog.md lives next to the database (dev, tests, and
the frozen app each get their own); Settings > Worklog adds an optional
mirror directory that receives the same entries in manifold-worklog.md.
Pointing the mirror at an Obsidian vault IS the Obsidian integration -
vaults are just files - and pointing it at a repo makes GPU work visible
to every agent session in that repo. Entries carry template, GPU,
region, instance, runtime, actual cost, output paths, and errors; the
job funnel and the autopilot _finish hook write them, and a write
failure can never break the work it describes.

**get_work_log MCP tool + GET /worklog.** Agents on another machine (or
too lazy to read files) get the same entries over the guarded gateway;
the agent skill now says to call it FIRST, before re-deriving state.
Alternative considered: a structured JSON log - rejected because every
consumer here reads prose (humans, LLMs, Obsidian); the database
already holds the structured truth and to_dict'ing it again adds a
format nobody asked for.

## 2026-07-18 — Autopilot project brief: runs get project context

**One persistent brief, included in every run's system prompt.** Autopilot
goals were isolated commands; the user's ask was for the agent to know
"the overall job". A single project_brief row (Autopilot page textarea,
GET/PUT /project-brief, audited) is inserted into the system prompt
BEFORE the goal line, framed as "the goal below is one step in this
project". Read at run start so editing mid-run never shifts a live run;
a read failure degrades to no brief, never a failed run. Alternative
considered: per-run brief parameter - rejected because the whole point
is persistence across runs; the goal field already covers one-off
context. Note: agents driving Manifold through MCP (Claude, Codex in a
repo) already have their own project context and do not use this - the
brief is for the standalone Autopilot case.

## 2026-07-18 — Filesystem deletion in-app + exact model-fit via HF

**Filesystem deletion, behind a type-the-name guard.** The Storage page
could create filebases but not remove them (orphans bill by GB-month
forever, console-only cleanup). DELETE /filesystems/{name} follows the
termination philosophy adapted to storage: refuse while attached (409),
and refuse (428) until confirm_name repeats the exact name - the
response states the GiB and region that would be destroyed. Deliberately
NO force flag and NO MCP tool: an instance has a rescue path, a
filesystem does not, so the only honest options are "type the name" or
"keep it", and a whole-volume destroy stays a human action (agents can
still create). Client delete_filesystem implemented across the
interface/real/mock/swappable/unconfigured stack; route quirk matches
create (/filesystems/{id}, not /file-systems).

**Model-fit reads exact sizes from the HF API when it can.** The
name-parse heuristic misses renamed forks and gated repos. The model-fit
route now asks the HF model API for the safetensors parameter/dtype map
(exact bytes per dtype - fp32 shards count as 4, INT4 as 0.5) and falls
back to the name parse on any failure; HF_TOKEN in .env (new, optional,
read-only scope) extends coverage to gated repos the account accepted.
Follows the image-checker injection rule: real lookup only in production
wiring, so tests never touch the network. estimates.py stays pure - the
I/O lives in hf_lookup.py and arrives as an optional `exact` argument.

## 2026-07-18 — Phase 63: swarm-audit hardening (worklog, bridge death, terminal)

A concurrent Gemini Flash audit (run-flash-swarm over the google.antigravity
SDK, workers on Vertex via gcloud ADC) swept the worklog, bridge-recovery,
and terminal code; every finding was verified against the code before any
fix, and roughly half were rejected as hallucinated or already-handled
(startup reconciliation of stale agent runs already existed; the download
416 "infinite loop" is unreachable; WebSocket text frames cannot split
UTF-8 client-side; scrollback replay bypassing flow control is a
documented one-shot design). What was real and is now fixed:

**Connection loss re-adopts instead of failing (dispatcher).** A transient
SSH drop mid-stream marked the task failed while its container - detached
under nohup by design - kept running (and billing) unseen. The
ConnectionError path now hands off to the same exit-file poller a backend
restart uses, settling the task with the container's real result. The
re-adopt probe also demands a NON-EMPTY exit file (`[ -s ... ]`): a bare
`cat` racing the wrapper's `echo $? > file` create-then-write read empty
output as "container gone" and failed a task that had just finished fine.

**Reconnect survives long outages (connections).** `base * 2**attempt`
overflowed float after ~1000 retries (an instance offline overnight), and
the OverflowError - raised inside the retry handler - silently killed the
supervisor. Exponent clamped; the delay was already capped.

**Terminal reattach no longer drops live output (terminal_sessions).**
attach() bound the socket only AFTER the awaited scrollback send, so
output pumped during the replay was recorded but never delivered. The
socket is bound before the send; frame order is preserved because the
replay frame is submitted first. Local pty output also flows through an
incremental UTF-8 decoder (a 4096-byte read can split a multi-byte
sequence; per-chunk decode rendered the halves as U+FFFD), and the
pty.fork child _exits(127) if exec fails instead of returning into
FastAPI with inherited fds.

**Honest state over guessed state (mcp_server, diagnostics).**
_pick_instance propagates "backend unreachable" instead of reporting
"connected instances: (none)"; sidecar diagnosis classifies a mid-probe
connection loss as probe-error (and stops probing the dead channel)
instead of concluding "sidecar-starting" from partial answers; _audit
posts carry a 5s timeout so a wedged backend cannot stack a second 60s
wait past the MCP client's kill window; upload_file gets _call's
non-JSON-500 guard. Worklog: cancelled and crashed autopilot runs now
write entries too (the outcomes the next agent most needs), tail() no
longer doubles the first entry's mark, and the GET /worklog read runs
off-loop. Worklog writes stay synchronous ON PURPOSE: single-process
single-writer (the MCP bridge only reads over HTTP), so file locking
would be theater, and tests assert entries immediately after the funnel.

**Dashboard.** Dock session ids fold in a monotonic counter (two clicks in
one millisecond minted colliding React keys); setOpen/setSessions updaters
are pure again (StrictMode runs them twice); uploadFile surfaces a dead
backend as a typed ApiError with a 120s stall budget instead of a raw
TypeError.

## 2026-07-18 — Phase 64: foundation hardening (worklog schema, safety interlock lock)

**The worklog entry schema is now a written contract.** worklog.py's
docstring formalizes the exact block layout consumers parse (split on
"\n## "), and failed jobs now carry the two fields the next agent needs
to judge a crash with the instance gone: an explicit `exit code N` line
and `last output:` - the final three log lines as a crash signature
(OOM traceback, CUDA error, etc.). Fields stay best-effort: absence
means unknown, never success.

**The no-filesystem-delete-over-MCP interlock is test-locked.** The
phase-62 decision (whole-volume destroys have no rescue path, so they
stay a human type-the-name action) lived only in prose; a new test
enumerates the bridge's registered tools and fails the build if anyone
adds a filesystem-delete tool. terminate_instance's force flag stays
exposed deliberately - instances have a rescue path and force is the
documented single explicit burn.

**Live validation, zero spend.** Phase-63's fixes were validated against
the RUNNING real-mode backend: live Lambda volume telemetry (6
filesystems, real bytes_used, none in use, 0 instances) and a 20,000
multi-byte-glyph flood through /local/terminal's pty - 20,000/20,000
received, zero U+FFFD - proving the incremental decoder on the wire, not
just in unit tests. No GPU was launched: live-instance validation waits
for an instance that exists for real work, per the no-spend rule.

## 2026-07-18 — Phase 65: pty lifecycle (zombie reaping, process-group hangup)

**Every local shell is now reaped; hangups take the whole group.** Nothing
ever waitpid()ed the pty child, so every exited local shell sat as a
zombie until the backend itself exited; and close_pty signalled only the
shell leader, so children it left running (a backgrounded watcher, a hung
CLI) lingered. _end_shell_group killpg-HUPs the group (pty.fork made the
child a session leader, so pid == pgid), reaps with waitpid, and
escalates to SIGKILL after ~5s if the group ignores the hangup. Wired
into both exits: explicit close AND natural shell exit. Three regression
tests fork real processes and assert ps shows the pid fully gone;
live-verified against the running backend (open+close -> zero zombies).

**What the phase-65 prompt asked for that already existed (no churn):**
WebSocket backpressure (ack-based 128KB/16KB watermarks + bounded pty
queue, superior to the requested socket-buffer heuristic), session
reattachment with capped ring-buffer replay (200KB scrollback +
session-token hot-swap, race-fixed in phase 63), and crash signatures in
the worklog (exit code + last output, phase 64). The requested 60s grace
window was rejected: the refresh-proof dock exists precisely so a frozen
tab can be reopened at leisure; grace stays the configurable 900s
(hub.terminal_grace_seconds). Local shell exits stay OUT of the worklog:
it records units of work, not UI session churn.

## 2026-07-18 — Phase 66: pty master-fd lifecycle (leak fix, idempotent teardown)

**The detached-exit fd leak.** Tracing the master fd from pty.fork
showed the leak was NOT the attached case (a live WebSocket funnels
teardown through kill -> close_pty either way) but the detached one: a
shell that exited after a refresh-and-never-reattach was only reaped
(phase 65) - its master fd was never closed, and the registry dropped
the exited session without closing it. One leaked descriptor per such
shell for the life of the backend. Proven by A/B: the new detached-exit
test fails on pre-fix code, passes with it.

**One idempotent teardown for both halves.** teardown_once() guards fd
close AND process-group hangup behind a single flag, because both are
unsafe to repeat after the kernel recycles the identifier: a closed fd
number may be an unrelated descriptor, a reaped pid may lead an
unrelated process group. The second hazard was found by an independent
zero-trust audit pass (fresh-context subagent), which failed its
sign-off on exactly the killpg half after passing the fd half - the
double-teardown call ordering (pump EOF, then the WS funnel's kill) is
real and routine, only the recycle window is narrow. Audit areas that
came back clean: no bare os.close paths, no add_reader on a closed fd
(kill cancels the pump before closing), no parent-held slave fd, no
registry pop that outruns closure.

**Measurement note.** The fd-churn tests count /dev/fd synchronously; an
asyncio.run inside the measurement window opens its own kqueue +
socketpair and reads as a phantom 3-fd leak. (The prompt's target file
"backpressure_pty_wrapper.py" does not exist; the audited subsystem
lives in main.py local_terminal + terminal_sessions.py.)

## 2026-07-18 — Phase 67: teardown escalation telemetry (and two real bugs it flushed out)

**Telemetry, not Prometheus.** The escalation ladder itself (HUP -> ~5s
async waitpid verification -> SIGKILL) already existed from phase 65;
what was missing was knowing which rung ended each shell. Manifold has
no metrics stack and its observability IS the audit trail plus logs, so:
TERMINAL_TEARDOWNS counts sighup vs sigkill teardowns, an escalation
logs a warning and fires an on_escalation hook that writes an audit row
with the pgid and the session's last output (TerminalSession.tail_text)
- the best clue to what ignored the hangup. Grace is now a parameter so
the uncooperative case is testable in 0.5s instead of 5s. SIGHUP kept
over the requested SIGTERM: it is the idiomatic "your terminal went
away" signal for a shell group.

**Bug 1, found writing the tests: reap tasks could vanish.** create_task
keeps only a weak reference; the phase-65/66 reap tasks were unreferenced
and could be garbage-collected mid-flight - a vanished reap means
zombies return and escalations never fire. _REAP_TASKS now holds strong
refs (discarded on completion), and _end_shell_group returns the task so
tests await it deterministically.

**Bug 2, a fork race with setsid.** pty.fork's child calls setsid
child-side, so a teardown racing a just-forked shell (a tab opened and
instantly closed) could killpg BEFORE the group existed:
ProcessLookupError, swallowed, shell never signalled - it then lived to
the SIGKILL escalation. signal_group() now falls back to a direct
kill(pid) when the group is missing but the process is alive. Surfaced
as ~25% test flakiness whose +5s runtime signature (full grace loop)
pointed at undelivered SIGHUP; the test spawner also waits for the
child's pgid to equal its pid before tearing down, and keeps master fds
open for the child's lifetime like production does (closing them early
put children in racy orphaned-tty states).

## Phase 68 — Per-Instance Idle Timeout (2026-07-25)

**What:** Users can set a custom `idle_timeout_seconds` per instance, both at launch (in the LaunchRequest/UI) and later (via `POST /instances/{id}/idle-timeout` and the Instance card). The value is clamped to a configurable min/max (default 5 min to 4 hours) to prevent unbounded billing or aggressive auto-termination. The `Dispatcher._check_idle` loop queries the database for this specific value, falling back to the global default.

**Why:** Idle timeout needs to be flexible based on the task (e.g., long background process vs quick interactive shell) while maintaining financial safety. A user-configurable timeout allows balancing convenience against cost. Clamping provides a hard limit against mistakes.

**Design choices:**
- Clamping is centralized in the orchestrator (at launch) and API (at update) so the database always contains valid values.
- Updates are audited to provide transparency.
- A nullable `idle_timeout_seconds` column allows older records or defaults to fall back to the global settings dynamically.

### Phase 69: One-Click IDE Attach

Implemented one-click IDE attach feature for VS Code and Cursor. Generated SSH config block with `# >>> manifold managed <instance_id> >>>` delimiters. Detected active IDE processes (`vscode-server`, `cursor-server`, and interactive SSH sessions) in sidecar telemetry to prevent idle auto-termination while the user is actively working in an IDE. Added UI to copy the ssh command and click links to open VS Code/Cursor remotely.
## 2026-07-25: Multi-Cloud Provider Abstraction (GCP)
- Implemented an abstract `CloudProvider` base class and `ProviderRegistry`.
- Migrated existing Lambda functionality to `LambdaProvider` implementation.
- Added `MockGCPProvider` and `RealGCPProvider` for Google Cloud support.
- Updated Dashboard forms and components to support provider toggling and badging.
- Plumbed `provider` through database schemas (`launches` table) and endpoints.

## Phase 70 — The Config Rosetta Stone (2026-07-25)

**Decided:** Implemented `render_template` in the backend to share the exact same string substitution and quoting rules as the dispatch execution, and added a `POST /templates/{name}/render` endpoint. The frontend `ParameterForm` now uses a split-pane layout to preview the rendered YAML configuration live as parameters are typed, with line highlighting based on the focused field. Added an "Edit as config" promotion flow that shifts the rendered configuration into the TemplateEditor.

**Why:** Rendering the configuration server-side ensures the preview never drifts from what the dispatcher actually executes. The split pane builds trust by showing exactly what will run, and the promotion flow allows easy transition from parameter entry to custom template authoring.

## Phase 71: Structured Lifecycle Events
We added a `task_events` table to the database to record task lifecycle events (`queued`, `launched`, `started`, `checkpointed`, `interrupted`, `resumed`, `synced`, `finished`, `failed`) and the instance ID they occurred on, as well as `cost_cents_at_event`. 
This is critical for providing a rich timeline and audit trail for end-to-end task execution.
The `GET /tasks/{task_id}/events` route exposes these events to the frontend.

## Phase 72 — Multi-LoRA & SGLang Subagent Engine Upgrades (2026-07-28)

**Decided:** Upgraded `templates/vllm-serve.yaml` and `templates/sglang-serve.yaml` with Python launcher scripts to support multi-LoRA adapter serving, RadixAttention prefix caching, and speculative decoding draft models.

**Why:** Local subagent swarms (e.g. Qwen-2.5 Coder, DeepSeek-R1 Distill, Llama-3.3-70B personas) need to run concurrently on a single multi-GPU instance without multiplying VRAM overhead or token costs. Multi-LoRA allows dynamically serving dozens of specialized adapter personas on top of a single base model. SGLang's RadixAttention provides zero-token-cost prompt-prefix caching across subagent turns.

**Design choices:**
- In `vllm-serve.yaml`: Added `enable_lora`, `max_loras`, `max_cpu_loras`, `lora_modules`, `speculative_model`, and `num_speculative_tokens`.
- In `sglang-serve.yaml`: Added `lora_paths` and `mem_fraction_static`.
- Mounted `{persistent}/outputs` read-only under `/data/outputs` in both serve templates so finetuned LoRA adapters produced by `axolotl-finetune` can be served directly by path without requiring a full merge first.
- Replaced direct binary invocation in `command:` with an inline Python launcher script that parses parameters, constructs CLI arguments conditionally, logs the exact command line, and calls `os.execvp()` to pass process signals straight through to the underlying engine.

## Phase 73 — MCP 2.0 Async Event Streaming & Human-in-the-Loop Governance (2026-07-28)

**Decided:** Implemented real-time Server-Sent Events (SSE) streaming endpoints and approval governance tools across `main.py` and `mcp_server.py`.

**Why:** External AI agents (Claude Code, Google Antigravity / AGY SDK, Codex, OpenClaw, Hermes) need real-time feedback when executing long-running fine-tuning or batch inference tasks on Manifold virtual machines. Streaming logs and lifecycle events over SSE allows external agents to track progress token-by-token and event-by-event without polling. Cost-based approval gates ensure spend-heavy operations (e.g. launching multi-node clusters or high-hourly-rate instances) require human approval before execution.

**Design choices:**
- In `db.py`: Added `get_task_logs_after` and `get_task_events_after` for efficient indexed sequence/ID queries.
- In `main.py`: Added `GET /tasks/{task_id}/logs/stream` and `GET /tasks/{task_id}/events/stream` endpoints returning `StreamingResponse(media_type="text/event-stream")`. Added aliases `/approvals/pending` and `/approvals/{id}` for human-in-the-loop governance.
- In `mcp_server.py`: Added `@mcp.tool()` FastMCP primitives `stream_job_logs`, `stream_task_events`, `get_pending_approvals`, and `decide_approval`. Maintained strict thin-client architecture (zero direct imports of backend internal modules; all calls route over HTTP/SSE).
- Test coverage: Verified with 504 passing tests across the entire backend test suite.

## Phase 74 — Critical hardening of the Phase 68–73 feature set (2026-08-10)

**Context:** An independent fresh-eyes audit of the Phase 68–73 work (commit `beee486` and the multi-cloud/cluster range) found the guards, the cluster feature, and several templates had been implemented *around* the safety invariants rather than through them. This phase fixes the critical set. Verification was behavioral, not just the test suite, because the prior work passed 523 green tests while shipping broken features (several tests were written against simulated routers that never exercised the real endpoints).

**Decided & why:**

- **Spend guard reads fresh state again (was a stale-cache regression).** The concurrency/budget guard had been switched to `cloud_provider.list_instances()`, which serves the real Lambda client's *cache* — reopening the two-quick-launches race. Added `fresh: bool = False` to `CloudProvider.list_instances` (threaded through `LambdaProvider` to the client; GCP fetches live regardless) and the guard now calls it with `fresh=True`. A spend guard must never admit on a stale snapshot.

- **One atomic admission for the whole cluster (was a full guard bypass).** `launch_cluster` looped `request_launch` per node; each per-node check saw the same empty baseline (siblings launch in detached tasks *after* admission), so an N-node cluster sailed past a 1-instance / $4-hr limit. Extracted the guard math into `Orchestrator._guard_capacity(*, cloud_provider, instance_type, unit_price_cents, added_count)`, shared by `request_launch` (added_count=1, wording preserved) and `launch_cluster` (added_count=node_count, checked *before* any DB row is created). It also counts in-flight launch rows via the new `db.pending_launch_count()` (`status IN ('launching','retrying') AND lambda_instance_id IS NULL` — non-overlapping with cloud-visible instances), which closes the same race for single launches. `node_count` is capped at 16. A mid-loop failure rolls back already-launched nodes and marks the cluster `failed`.

- **Startup zombie-closer extended.** Counting pending rows meant a launch row orphaned by a killed process (e.g. `--reload`) would hold a guard slot forever. `resume_pending_launches` now also fails orphaned `launching`/`retrying` rows with no instance id and no live task, matching how it already closed orphaned `booting` rows.

- **Terminating a provisioning cluster no longer bills phantom nodes.** `terminate_cluster` now cancels the in-flight `_launch_tasks[…]` for a node that has no `lambda_instance_id` yet (await under `contextlib.suppress(CancelledError)`) and re-reads the row in case the task won the race; and `_launch_with_retry` re-checks launch status before each `launch_instance`, aborting if already `terminated`. Closes the window where a "terminated" node kept booting and billing.

- **Cluster templates are loopback-only (was a public RCE surface).** `ray-cluster`, `vllm-cluster`, `deepspeed-cluster` had `network: host` with services bound to `0.0.0.0` — exposing an unauthenticated Ray dashboard (job-submission = RCE), an open vLLM API, and a torchrun rendezvous port on the instance's public IP, violating the "nothing off-loopback but sshd" rule. Removed `network: host`; the Ray dashboard binds `127.0.0.1`; and because real multi-node rendezvous over the managed tunnel is not yet implemented, the worker/multi-node code paths now exit 1 with a clear "not yet supported" message instead of silently opening the network. Real cross-node bootstrap is deferred to a later phase.

- **Broken inline-Python launchers fixed (regression from Phase 72).** The Phase 72 change that replaced direct binary invocation with an inline `python3 -c` launcher shipped a YAML folded-scalar (`>`) defect: the script rendered with a leading space (`IndentationError` on line 1) and a backslash inside an f-string expression (`SyntaxError` pre-3.12), so `vllm-serve`, `sglang-serve`, and the three cluster templates would crash at container start — the launcher never actually ran. Rewrote all five so the embedded Python compiles (first statement on the `-c '` line, blank lines between top-level statements, `" ".join(cmd)` on its own line). Runtime argv is unchanged. The `deepspeed-cluster` image was also moved from the dead `winglian/axolotl:*-py3.11-*` pin to `axolotlai/axolotl:main-py3.12-*` (the namespace this repo already uses elsewhere).

- **Clients cannot silently force past the data-safety guard.** The dashboard cluster-terminate button called `terminateCluster(id, force=true)` under a dialog that promised files would be saved — a client path around the rescue-before-destroy rule. It now defaults to `force=false` and surfaces a blocked rescue with the same affordance `InstanceCard` uses (retry-then-terminate / explicit "terminate anyway" only after a block). `force` remains reachable only as a deliberate, post-block user choice.

- **Frontend GCP config reaches the backend.** `setGcpConfig` posted to `/settings/gcp` (404); corrected to `/settings/gcp-config` with the real `{valid, applied_live}` response shape.

- **Repo hygiene.** Removed the committed regex self-patching scripts (`patch_main.py`, `patch_mcp.py`, `patch_orchestrator.py`), a byte-identical duplicate asset, and the 45 MB packaged DMG from tracking; added `*.dmg`/`*.msi` to `.gitignore`. Two Claude session transcripts that leaked local paths and unrelated production infra identifiers were purged from history (the repo is public), and the leaked infra secrets should be rotated as a precaution.

- **Deferred to a follow-up phase (not in this critical set):** the non-functional Local Subagent Engine routes (`format_tool_call` arg-order bug + never-registered endpoints), the IDE-attach 500 (references non-existent `Settings` fields), the `RealGCPProvider` `NotImplementedError` that 500s the instances view when a project id is set, the events-SSE drop bug (`kind` vs `event`, second-precision collision), and the new panels' inverted-palette recolor. These are broken-but-contained and tracked for phase 75.

**Test coverage:** 6 new backend tests (atomic cluster over-budget/over-concurrency rejection, node-count cap, terminate-cancels-in-flight, launch-aborts-when-terminated, resume-fails-stale-pending); full suite 529 passing. Cluster guard rejection, no-ghost-row, template compilation, and the terminate response contract were additionally verified against a running mock backend.

## Phase 75 — Repair of the deferred Phase 68–73 feature set (2026-08-10)

**Context:** The features Phase 74 flagged as "broken but contained" and deferred. Each was shipped in `beee486` passing green tests that never exercised the real code path. Verified the same way as Phase 74: three parallel implementers on disjoint files, an independent critic on the full diff, then live behavioral probes against a running mock backend — not the test suite alone.

**Decided & why:**

- **Local Subagent Engine now works and rides the managed connection.** Two defects: (1) `POST /subagents/dispatch` 500'd on every call because the route passed `tools` into `format_tool_call`'s `role` positional — fixed to keyword args; the route now maps engine errors to honest statuses (`503` no healthy endpoint, `502` upstream failure, `422` bad role) instead of a raw 500. (2) The engine registered a bare `http://127.0.0.1:{port}` and hit it with raw httpx from the backend host, which cannot reach a model served on a GPU instance and violated the "instance comms ride the managed SSH forward" rule. Reworked the registry to hold a `SubagentEndpoint` that is either instance-served (a `ManagedConnection` + remote port, dispatched through `RealModelClient`'s per-call SSH forward, exactly like `model_client.py`) or local (a direct loopback URL, correct for Ollama/LM Studio on the backend host). The dispatcher registers a served model on task-ready and deregisters in the `_finish_task` funnel, keyed on `instance_id:port` (which also fixes a same-port collision that made deregistering one instance drop another). **Verification limit:** the SSH-forward *mechanics* are unit-tested with a fake connection (correct remote port forwarded, listeners closed, model name on the wire), but true end-to-end dispatch to a live vLLM/SGLang model over a real `asyncssh` forward can only be validated on real GPU hardware at the phase gate — mock mode has no real forward. Not claimed as e2e-verified. Dynamic LoRA hot-loading over the forward is left unimplemented (rare path; the served model is still selected via the payload `model` field).

- **One-Click IDE Attach works.** The route referenced `settings.ssh_key_path` / `settings.host_keys_path`, neither of which exists, so it 500'd on the happy path. Fixed to `os.path.expanduser(settings.ssh.private_key_path)` and the real `<db dir>/host_keys.json` that the ConnectionManager builds its `HostKeyStore` from. `SSH_CONFIG_PATH` stays a call-time module global so tests patch it to a temp file; verified live that attach writes a valid block and terminate removes it via `remove_ssh_config_block`.

- **Task events stream stops dropping events.** `stream_task_events` deduped on `ev.get('event')` — a field that doesn't exist (events use `kind`) — so with second-precision timestamps all events in one second collapsed to one. Rewritten to a row-id cursor via the existing `get_task_events_after` (mirroring the logs stream's `seq` cursor), with a 15s heartbeat and a max-duration cap. The MCP `stream_job_logs`/`stream_task_events` tools were switched from a 30s-timeout SSE socket (which failed on any quiet training run) to bounded cursor polling; the MCP thin-client AST guard still passes.

- **Enabling GCP no longer bricks the app.** `RealGCPProvider` raised `NotImplementedError` for everything once a project id was set, and the orchestrator's provider sweeps caught only `LambdaAPIError` — so setting `GCP_PROJECT_ID` 500'd `/instances` and silently disabled Lambda adoption too. Read methods now degrade to empty (warn once); write methods raise a typed, catchable `ProviderError`. The registry gained a public iteration API (`items()`/`all_providers()`), and `instances_with_state`/`adopt_running_instances` isolate each provider in its own try/except — one failing provider logs a warning and is skipped while the others still return. A partial-list failure now skips the connection-reap pass entirely, extending the existing "only reconcile on a fully successful list" invariant to the multi-provider case. (Known-latent: `ProviderError` is not yet caught by a caller because GCP launch isn't reachable in the normal flow — to be handled when GCP launch is implemented.)

- **Cluster telemetry/SSH resolve to real instances.** Cluster nodes stored a launch id where the dashboard needed the cloud instance id, so telemetry never showed data and the SSH-head button docked a dead terminal. `get_cluster_nodes` now resolves each node's `lambda_instance_id` (null until booting) and live `status` from its launch row (single source of truth; the dead `update_cluster_node_status` is left superseded). The dashboard consumes `lambda_instance_id` for telemetry/SSH/keys with a "provisioning…" fallback, and `MultiGpuTelemetry` feeds `launch.lambda_instance_id` (not `launch.id`) to the chart.

- **Agent context can't hoard credentials or grow unbounded.** Removed `session_tokens` from the model, update path, request schema, and MCP tool (secrets stay in .env). Added an idle TTL and a max-context cap with least-recently-seen eviction.

- **The new panels look like one product.** ClusterPanel, VisualTaskGraph, MultiGpuTelemetry, and TelemetryChart were written against stock Tailwind zinc, but the app inverts that scale, so they rendered ink-on-ink with light patches. Recolored to the app's role tokens (matching InstanceCard/LaunchForm), removed the neon/glow flourishes, and gated the panels' empty states so the default screenshot reads as intentional.

**Test coverage:** ~30 new/updated tests across the six areas, all hitting the real app (the old simulated-router test for subagents was deleted and rewritten). Full suite 547 passing; dashboard builds clean. Subagent 503/422 statuses, IDE attach happy path + config cleanup, GCP-enabled instances view, and same-second event delivery were additionally verified against a running mock backend.


## Phase 76a — Spend accounting: an honest number, or an admitted unknown (2026-08-10)

**Context:** Manifold could start GPUs but could not say what they had cost. The gap is not arithmetic — rate x time is easy — it is *evidence*: which launches actually billed, for how long, and what we genuinely do not know. An estimate that is wrong is advice; an accounting number that is wrong is a lie, so every choice below picks the direction that fails loudly rather than the one that looks tidy. The formula lives in exactly one place (`backend/app/spend.py`, pure functions, no I/O and no clock of its own); routes, clients, and the dashboard may only display what it returns.

**Decided & why:**

- **The billing anchor is `launched_at`, and it deliberately over-reports.** Verified Lambda facts: billing starts when the instance passes health checks, and time is charged in one-minute increments (so 45m01s bills as 46 minutes). `launches.launched_at` is stamped earlier — when Lambda *accepted* the launch — and boot is not free time on a big box (15–30+ minutes on multi-GPU SXM4), so the difference is real money. **Alternatives:** anchor on `active_at` (closest to the invoice, but null for every launch that never reached active — precisely the launches most likely to have billed unnoticed), or subtract a modelled boot time (a fabricated correction dressed as precision). **Why:** a spend-safety tool must err upward. We anchor on acceptance, round *up* to the minute, say so in the one `DISCLAIMER` string every spend surface carries, and expose `boot_seconds` per launch so the user can see exactly how much of the number is boot. The direction of the error is a design decision, not an accident, and it is written down where the user can read it.

- **`resolved_at` is a new column because `terminated_at` means "we SAW it stop".** The reconcile sweep now writes `last_seen_at` (the last sweep that listed the instance alive) and `resolved_at` (the sweep that concluded it was gone) — never a guessed `terminated_at`. **Alternatives:** stamp `terminated_at = now` when an instance disappears (one column, no new state), or backfill it from the last telemetry sample. **Why:** both fabricate an observation. A launch that boot-timed-out six weeks ago and was never reconciled would print a five-figure "final" cost that never happened, and nothing downstream could tell that total from a real one. Instead such a launch is `unresolved`: `usd = None` plus a range. Two of the six `COST_STATES` carry `usd = None` and are reported beside the totals with their launch ids, never folded in as $0 — a fabricated zero is the one number a spend page must never show.

- **An `unresolved` range is `rate x [min, max]` where BOTH edges come from evidence, and the ceiling is the MINIMUM of every applicable bound.** This took three corrections, each of which had shipped a confident number in place of an unknown, so the reasoning is recorded in full:
  1. The first cut used `now` as the ceiling. That grew without bound: a six-week-old boot timeout on an SXM4 box reported "$1.33 to $37,580", and the figure rose every day nobody looked at it. **Why that is provably wrong, not merely ugly:** `unresolved` is only reachable when the row's own provider listed successfully and did *not* list this instance — so we have positively confirmed it is not running now. Anything still alive classifies as `orphaned` by construction. "It might have billed right up to this moment" is therefore a claim we have already disproved.
  2. The second cut ranked the bounds and took the first match, with `resolved_at` first. That priced a real seeded row — never active, never sighted, `resolved_at` stamped five days later by the first sweep that looked — at **$218.93** for a box that never passed a health check. **Evidence of absence at time T does not imply presence until T.** Each bound is *independently* an upper bound, so the ceiling takes `min()` over all of them rather than the first one that applies.
  3. `active_at` gates the boot-window term. `boot_timeout_seconds` bounds a launch only when it was *never demonstrably alive* (no `active_at`, no `last_seen_at`); a row that came up and crashed six hours later may have run for days, and capping that at the boot window would under-report. The floor follows the same completeness rule: `last_seen_at`, else `active_at`, else **0.0** — with no sighting at all the honest minimum is zero, because it may have died immediately.
  Adding evidence about a row can only tighten its ceiling, and `bound_basis` names which bound won so a UI can explain the width instead of printing a bare pair of numbers. **Alternatives:** a point estimate at the midpoint (a fabrication with error bars filed off), or refusing to show unresolved rows at all (the money is real; hiding it is how it goes unnoticed).

- **`UNWATCHED_GRACE_SECONDS = 3600` is the module's one heuristic, and it is deliberately generous.** `last_seen_at` is written only by the reconcile sweep inside `instances_with_state()`, which runs when something asks for the instances view — a dashboard poll or autopilot. The dispatcher's 30s adoption loop does **not** reconcile. So sightings stop the moment nobody is looking and the real gap between the last sighting and the disappearance is unbounded: hours, overnight, a weekend. An earlier comment claimed the sweep ran every 30s and sized the grace at 60s on that false basis. **Alternatives:** one sweep interval (rests on a sweep that does not exist), or derive it from the actual gap between sightings (we store only the latest, so there is no gap to measure without a second column). **Why an hour:** under-reporting is the failure this module exists to prevent, and being generous here is safe by construction — the ceiling is a `min()`, so a wide grace simply loses to a tighter evidenced bound (`resolved_at`, stamped the moment a sweep concludes) instead of inflating anything past it.

- **Liveness outranks price.** `hourly_rate_cents` is nullable, and the first cut checked it before checking whether the instance was alive — so a running box with no recorded price classified as `rate_unknown`, which zeroed `orphaned.count`, dropped it out of `live_burn_usd_per_hour`, and silenced the "this is burning money right now" alarm for exactly the row that most needed it. A live row now reports `billing`/`orphaned` with `usd = None`: known burning, unknown cost. `rate_unknown` still outranks `unresolved` (without a rate there is no money axis to build a range on), and an observed stop still outranks liveness (`terminate()` stamps at *issue* while a provider can keep listing the box for seconds afterwards, and checking liveness first would re-open a settled cost). `rate_unknown_count` counts by evidence — every row whose missing price cost us a number — rather than by state, so the signal survives the reordering.

- **Accepted limitation: an `unresolved` ceiling bounds what we can EVIDENCE, not what the account was charged.** A boot timeout does not terminate anything; the orchestrator's own error text says the instance "may still be running and billing". So `capped=True` means "bounded by the last thing we could prove", never "proven maximum", and this is the one place the module does not strictly over-report. **Why it is acceptable:** the gap is narrow by construction — anything genuinely still running is listed by its provider and classifies as `orphaned`, never `unresolved` — so the residual unknown is only "how long did it run after everyone stopped watching". It is named in the code, in `launch_cost`'s docstring, and here rather than papered over, because a reader who mistakes that ceiling for a guarantee would draw exactly the wrong conclusion from `capped`.

- **`ProviderUnavailable` gates every conclusion, per provider.** Phase 75 made a broken provider degrade to an empty list instead of 500-ing the instances view. That traded a crash for a **silent-data hazard**: an empty list is indistinguishable from "nothing is running", so the next sweep would have written off every launch of an unreachable provider as stopped — and, with spend on top, quietly zeroed the bill for boxes that were still burning. The sweep now tracks which providers actually *answered* (`listed_providers`) and `_may_conclude()` judges a row only if its own provider is in that set; `spend.launch_cost` takes the same `provider_listed` flag and keeps a live row billing when the evidence is absent. `live_ids=None` (no snapshot at all) means "trust the row" for the same reason. A crash is a visible failure; a silently wrong dollar figure is not, and the fix for the first must not create the second.

- **Bucketing is local to a caller-supplied `tz_offset_minutes`, with an accepted ≤1h DST defect.** Without it, a PST user's 6pm launch lands in tomorrow every evening. The offset is a single fixed number, so a window that straddles a DST change mis-buckets launches near the boundary by up to one hour — a launch within an hour of local midnight on a changeover day can land in the adjacent day. **Alternatives:** a full IANA zone (correct, but pushes zoneinfo, a zone-name round trip, and per-row timezone math into what is otherwise pure arithmetic), or bucket in UTC only (wrong for everyone west of Greenwich, every single evening). **Why:** the defect is bounded, twice a year, and never changes a *total* — only which day a launch is attributed to. Every response echoes `timezone_offset_minutes` and `timezone_label` so the user can see which midnight the numbers used. Revisit if per-day attribution ever becomes contractual.

- **A launch is attributed wholly to the day it STARTED.** **Alternative:** split a multi-day run across the days it spanned. **Why:** splitting makes every historical bucket depend on when you asked, so yesterday's chart changes shape overnight. Whole-launch attribution is stable and explains the one-day spikes a 52-hour fine-tune produces.

- **The spend routes read the last sweep, never the cloud.** `Orchestrator.last_cloud_snapshot()` returns copies of the ids and providers from the most recent `instances_with_state()` sweep; `/spend/*` pass them straight to `spend.py`. **Alternatives:** a fresh `list_instances()` per request (these routes are polled — that is an API call per poll, and the page's load time becomes the cloud's latency), or no evidence at all (rows trusted blindly, so an orphaned instance never surfaces). Before the first sweep the snapshot is `(None, None)`, which the cost model reads as "trust the row" — the safe direction.

- **Route validation is a translation, not a second copy of the contract.** `bucket` and `by` are validated by `spend.py` (which owns the valid values); the routes catch its `ValueError` and return a 400 carrying that message, and clamp `days` to 1..365 so a hand-typed `days=999999` cannot gap-fill a million buckets. A re-listed enum in `main.py` would be free to drift from the module that means it.

- **Every spend response carries `"mock"`.** Same rule as `/instances` and `/settings/status`. A dollar figure in a screenshot with no demo marker is the worst artifact this project could publish, and agents act on this data.

- **Mock demo history is real-shaped, not contorted.** `MANIFOLD_MOCK_SEED_DAYS=N` (mock mode only; 0 = off) fabricates N days of launch history so the spend page has a past. The seeder is gated twice — an explicit `mock=True` *and* a `<stem>-mock.db` filename read back from the live connection via `Database.open_path()`, not taken from the caller's argument — and every row it writes is greppable (`seed-0001`, …) with one `mock_seed` audit entry each. That second gate was originally written against the caller-supplied path string, which meant the one case it claimed to catch (right path, wrong database) was the one case it could not: a review demonstrated it writing twelve fabricated launches into a real ledger. A gate on a function that fabricates money has to ask the connection where it is actually writing. The fixture's one still-running launch originally carried **no** instance id, purely to stop the reconcile sweep closing it; that made the demo report `unresolved` and a live burn of `$0.00`, and it was a row shape real data cannot produce (a launch reaches `active` only *after* its instance id is stored). **Decided:** give it a real instance id and have `register_live_instances()` put a matching instance into the mock cloud's listing, so the claim is true on both sides. **Alternatives:** special-case `seed-` rows in the sweep or in `spend.py` (fixture knowledge leaking into the code that must be trustworthy). **Consequence, accepted:** that instance is running as far as every guard is concerned, so it consumes the concurrency slot and its $4.29/hr counts against the hourly budget — exactly as a real box would. Seeding is opt-in for that reason.

- **`db.create_launch` gained optional `launch_id` / `created_at` instead of being monkeypatched from outside.** The seeder had been rebinding `app.db.uuid` and `app.db.utcnow` inside a context manager to mint `seed-` ids at fabricated times. Two default-`None` parameters leave every existing caller byte-identical and keep `db.py` the only writer of the launches table. A fixture's convenience must never become a live writer's hazard.

- **One read-only MCP tool, `get_spend`.** An agent could launch GPUs but could not ask what it had spent, so it could not self-limit. The tool routes through the same `_call()` helper as every other (the AST thin-client guard still passes: no new imports), and its docstring states plainly that the number is Manifold-observed and an upper bound, that console-launched instances and filesystem storage are outside it, and that unknown costs are unknown rather than free.

- **Telemetry retention is accepted debt.** `telemetry_samples` still grows without bound; this phase only added the `(instance_id, at)` composite index so the windowed reads do not scan the whole table as it does. A retention policy (or rollup) is deferred, and named here so it is a known cost rather than a surprise.

- **Localhost trust, unchanged and now more valuable.** The backend binds to localhost and has no auth; the spend surface adds no new authentication, so it inherits that posture. It is worth restating because the new endpoints expose a complete financial history of the account — anything that can reach the port can read it. That is the same trust boundary the audit log and `.env`-backed settings already sit behind, and it is acceptable only as long as Manifold stays a local, single-user tool. Any future remote/shared deployment must solve auth *before* exposing `/spend/*`.

**Test coverage:** `tests/test_spend.py` (the six states and their precedence, minute round-up, each bound and which one wins, the ceiling proved identical at 40/80/365 days of row age, `active_at` exempting a row from the boot cap, a live row with no price still reporting as burning, tz bucketing, the aggregates), `tests/test_reconcile.py` (observed vs inferred stops, `last_seen_at` stamping, orphan repair leaving `active_at` NULL, per-provider scoping), `tests/test_mock_seed.py` (both gates, fixture shape, the running instance surviving a real reconcile sweep), `tests/test_spend_routes.py` (route shapes, timezone echo, 400s, day clamp, the demo marker, the no-cloud-call rule, seeding on/off and never in real mode, the MCP tool + its audit row). Full suite 639 passing.

Two of the three range corrections above were caught only by probing a seeded backend end to end (`MANIFOLD_MOCK_SEED_DAYS=30`, then reading `/spend/summary`), while the unit suite stayed green throughout. Unit fixtures encode the shapes we thought of; the seeder produces the shapes the system actually makes. Probe the running product before believing a number.

## Phase 76b — Idle spend: report-only, and unmeasured is never idle (2026-08-11)

- **A telemetry sample now describes the WHOLE BOX, and that is a safety fix rather than a completeness one.** The sampler recorded `gpus[0]` and nothing else, so on a multi-GPU instance `vram_used_mib` was a GPU-0 figure: a run that filled GPU 3 and left GPU 0 nearly empty reported low peak VRAM, and the right-size hint keys on exactly that number. The failure mode is the one the hint's own design note calls out — **a false "downsize" that OOMs the next run destroys trust** — reached not through a bad threshold but through an under-reported input. One row per sample still, but `vram_used_mib` and `util_pct` are now the **MAX** across the box's GPUs (max tightens the hint, which is the safe direction), plus two new columns: `util_pct_mean` (the mean across the cards in that sample) and `gpu_count`. **Alternatives:** one row per GPU (correct, but rewrites every reader of `telemetry_samples` and the estimates contract with it, for a number the hint would immediately collapse back to a max), or keep GPU 0 and document the limitation (the limitation is an OOM).

- **`telemetry_summary`'s `AVG(util_pct)` changed meaning on multi-GPU boxes, and it was allowed to.** It used to average GPU 0's utilization; it now averages the per-sample **maxima**, i.e. "how busy was the busiest card, on average". That is a shipped, user-visible number on the History page whose definition moved, so it is recorded here rather than left for someone to discover. **Why the max and not the mean:** `utilization_summary` feeds the right-size hint, and a hint that downsizes a box because seven of its eight GPUs were quiet is the exact OOM above. **Why the change is acceptable:** on a single-GPU box the number is bit-identical to what it always was, and on a multi-GPU box the old number was GPU 0's utilization presented as the instance's — not a different definition of a right answer, but a wrong one. Historical rows sampled before this phase keep their old meaning and cannot be corrected; they are single-column data about one card, and nothing marks them, which is an accepted (small) discontinuity in the History page's average.

- **ABSENT is not ZERO: every telemetry metric column is nullable, and the sampler writes NULL rather than 0.** A sidecar is frozen into an instance's cloud-init at launch, so a box that has been running since before a field existed reports a payload without it. `int(gpu.get("utilization_pct", 0))` would have turned "this sidecar does not report utilization" into "the GPUs were doing nothing" — and idle-spend accounting would then have billed that instance's entire lifetime as idle. The sampler collects only the values actually present and records NULL when there are none; `spend.idle_spend` reads NULL as unmeasured. **Alternatives:** version the sidecar payload and branch (more moving parts to answer a question NULL already answers), or skip the sample entirely when a field is missing (throws away the VRAM reading, which the old sidecar *does* report).

- **`spend.idle_spend` is REPORT ONLY, and the rule is structural rather than a current limitation.** GPU utilization may report but must **never** gate a destructive decision: low utilization is not proof that no work is happening (a memory-bound job and a served model between requests both read as idle), so idle auto-termination stays keyed on jobs and terminal activity and is deliberately unaware of `idle_spend` and its settings. The one action idle spend takes is raising a notification, which asks a person.

- **Idle accounting reads `util_pct_mean`; the right-size hint reads `util_pct` (the max). The two never cross.** If idle read the max, one busy GPU out of eight would hide seven idle ones and idle spend would be **systematically under-reported** — the single direction a spend-safety tool must never err in. If the hint read the mean, it would downsize a box on the strength of the quiet cards and OOM the next run. Each number takes the aggregate whose error runs in its own safe direction, which is why both columns exist instead of one.

- **A sampling gap is UNKNOWN, not idle.** Each sample speaks for at most `telemetry.sample_seconds` from its own timestamp and never past the next sample (so spans cannot overlap when sampling runs early); everything else in the window — before the first sample, after the last, and every gap between — is `unknown_seconds`. **Why:** the alternative is that an instance which went unreachable accrues idle time for the whole outage, which bills a user for being unmonitorable and reports the penalty as money. It also means boot lands in the window as unmeasured, which is exactly what it is: no sidecar is answering yet.

- **No samples at all is UNKNOWN, not zero idle.** Zero rows is the *normal* case for an adopted instance whose sidecar never came up and whose ssh fallback failed, as is a window of samples that all predate `util_pct_mean`. Both return `idle_seconds=None` with `unknown_seconds` covering the whole window, so a UI can say "not measured" and can never print `$0.00` about an instance nothing was ever known about. Same discipline as `launch_cost`'s `usd=None`, and the responses carry `coverage` so "$0.00 idle" over 2% coverage cannot be read as "$0.00 idle".

- **The window is `[launched_at, COALESCE(terminated_at, resolved_at, now)]`, and `active_at` cannot start it.** `active_at` looks like the better anchor — billing starts nearer to it — but Phase 76a leaves it **NULL on every orphan-repaired row** rather than fabricating a boot it never observed, so anchoring there would silently drop exactly the abandoned instances this accounting exists to find. Boot time therefore sits inside the window as unmeasured time.

- **It is called "idle spend", never "wasted spend".** Low utilization may be a memory-bound job, a served model between requests, or a data-loading stall. "Wasted" is a claim about whether the money bought anything, and we cannot support it; "idle" is a claim about what the GPUs reported, and we can. Every surface carries `IDLE_SPEND_DISCLAIMER`, which says both that idle is not wasted and that unmeasured time is not idle.

- **No fleet-wide idle-spend total on `/spend/summary`, deliberately.** That route is polled and reads exactly one query (`db.list_launches()`). An aggregate would need either one windowed sample load per launch — one query becoming N — or a `GROUP BY` over `telemetry_samples`, which **cannot reproduce the same number**: the span math needs each sample's *next* sample and each launch's own window, and a count-based approximation would silently convert sampling gaps into measured time, which is the precise under-reporting `idle_spend` exists to prevent, in a second implementation of a number `spend.py` insists on owning once. A wrong fleet total is worse than no fleet total. Revisit with a rollup table, not with a clever query.

- **The `instance_idle` notification fires once per instance, gated on time AND money.** Both gates because either alone misfires: 30 idle minutes on a cheap box is not worth an interruption, and $1 of idle spend on an 8xH100 happens in three minutes. An unknown cost fails the gate outright — "idle for a while, value unknown" is not worth interrupting someone for, and the message would have no number in it. Dedupe is `db.notification_exists(kind, ref)` on `idle:<instance_id>`, i.e. in the **table**, not in memory: the condition is still true on the next telemetry tick, and an in-memory set would re-ping everything after a backend restart. `NotificationCenter.notify_once()` requires a `ref` rather than degrading to `notify()` without one, because that degradation is the every-tick bug it exists to prevent.

- **Adding a notification kind is seven coordinated touchpoints, and a missed one fails SILENTLY.** `NotificationPrefs.wants()` returns False for an unknown kind, so a kind listed in `NOTIFICATION_KINDS` without a matching bool field is dropped with no error anywhere — the feature ships dead and nothing says so. `tests/test_unattended_safety.py::test_every_notification_kind_has_a_toggle` now asserts the two lists agree, so the next kind that lands in only one of them fails a test instead of failing in the field.

- **`db.record_telemetry_sample` gained an optional `at`.** Same shape and same reason as `create_launch`'s optional `launch_id`/`created_at`: a test needs samples laid out along a timeline, and the alternative is monkeypatching `db.utcnow` or writing rows through `_execute` from outside. No production caller passes it.

**Test coverage:** `tests/test_idle_spend.py` (the window and its three end bases; no-samples and old-sidecar-samples both unmeasured rather than zero; a gap, the pre-first-sample span, and out-of-window samples all unknown; the idle/busy split and its dollar figure; **idle reading the mean while the max says 99%**; the short-window refusal; `idle_usd=None` on an unknown rate; spans not overlapping under fast sampling; the whole-box recording with max/mean/gpu_count; absent fields recording NULL; the windowed read; the ping firing once with money in it, staying quiet below the money gate, never firing on unmeasured time, and honouring config), `tests/test_estimate_routes.py` (idle spend beside the right-size hint on one response, and unmeasured without telemetry), `tests/test_unattended_safety.py` (every kind has a toggle).

## Phase 76b — The max-lifetime ceiling, and the loop that carries it (2026-08-11)

- **The ceiling is anchored on `launches.launched_at` and read with wall clock, never `_clock()`.** The dispatcher's `_clock` defaults to `time.monotonic`; `launched_at` is a UTC ISO string in SQLite. Subtracting one from the other produces a number with no meaning, and that number decides whether a paid instance is destroyed. Wall clock is also the only anchor that survives a backend restart — which is the entire reason the ceiling lives in the database rather than in a timer. **Accepted cost:** a forward system-clock jump fires the ceiling early. That is acceptable *because the ceiling terminates with `force=False`*, so the worst case is an early, data-safe teardown that rescued first. **Alternative rejected:** monotonic bookkeeping, which cannot survive the restart the feature exists to survive.

- **The ceiling fires THROUGH a served model and defers only to a BATCH job.** `_is_server` is true for any template that publishes ports, and a `vllm-serve` task never leaves `running`. A ceiling that deferred to "any running task" would therefore be permanently unreachable on the most expensive workload Manifold runs — a feature that does nothing, which is worse than not shipping it. A batch job has a 90%, and destroying a fine-tune at 90% to save a billing hour is the trade this project refuses to make; a daemon has no 90%. **The IDLE verdict was not touched:** it still protects the full `auto_owned` and `pinned` sets, so a served model is as safe from idle termination as it has ever been. Two verdicts, two protection sets, on purpose.

- **The auto-managed carve-out excludes `terminating`, but that state gets a notification rather than a destroy.** `_OWNING_LIFECYCLE` includes `terminating`, and a blocked auto-managed teardown deliberately parks there retrying `force=False` forever. Treating that as "the lifecycle has this covered" would make the ceiling unreachable in the one state where money burns without bound. But issuing our own terminate there is also wrong: the lifecycle is already retrying, the outcome would be the same block, and racing it re-enters `rescue()` twice. So the ceiling notifies, naming what is stuck, and destroys nothing. **The literal control-flow sketch in the phase design collapsed this case into the "else: terminate" arm; the prose in both the design and the phase brief required "no second terminate, but DO notify", and the prose won.**

- **Out-of-range ceilings are REJECTED, never clamped, and the floor is boot-aware.** `launched_at` is stamped when the provider *accepts* the launch, before boot, and boot is 15-40 minutes on a multi-GPU box (`launch.boot_timeout_seconds` is 2400). Reusing `idle.timeout_min_seconds` (300) would let someone set a 30-minute ceiling on an 8xH100 and have it destroyed the instant it first connected, after paying for the whole boot. The floor defaults to `boot_timeout_seconds + idle.timeout_seconds` (4200s) and the rejection message names the boot budget. Silently doubling a number the user typed into a control that destroys instances is its own kind of lie: they would believe the box dies at 30 minutes and find it alive at 70. One definition (`orchestrator.max_lifetime_bounds` / `validate_max_lifetime`) serves both write paths, because a bound two call sites compute separately is a bound with a hole in it.

- **An unreachable instance outlives its ceiling, and the copy says so.** `rescue()` returns an empty report when the connection is down, so terminating an unreachable box destroys its data behind a rescue that did nothing. The loop therefore refuses, records it once, and pings once. Every surface reads "Manifold terminates it then, **if it can reach it and save its files first**" rather than promising a bound that SSH can break.

- **Ceiling fields sit on the INSTANCE dict, not inside `inst["idle"]`.** `idle` is `None` whenever the instance is not connected — which is exactly the box whose ceiling the user most needs to see (see above). `test_hardening.py::test_instances_expose_idle_countdown` still asserts the `idle` key set exactly, now with a comment saying why the ceiling is not in it.

- **Deferrals and ceiling pings dedupe in memory; the blocked-termination retry backs off.** The idle loop runs every 15s: an audit row per pass is 5,760 rows a day per instance, and the shipped `_notify_blocked` fired an in-app row *and* an OS ping on every blocked retry — about four desktop notifications a minute, indefinitely, all saying the same thing. Now: one ping per blocked instance until the unsaved file **set** changes (paths only, since sizes and error strings jitter between attempts), and blocked retries back off 15s → 30s → 60s → … → 15 min per instance, because each retry re-runs the entire rescue (sidecar walk, whole-scratch rsync, per-file SSH downloads) against files that have not moved.

- **`_terminate_for(instance_id, kind, detail)` takes no `force` parameter and no `**kwargs`.** It is the single destructive call in the loop and it calls `terminate(force=False)`. The absent `**kwargs` matters as much as the absent `force`: it is how a `force` argument gets added by accident later. Its docstring says outright that adding one would be adding an automatic destroy path, which needs its own phase and its own gate.

- **Per-instance exception isolation in `_check_idle` (pre-existing bug, fixed here).** Only `TerminationBlocked` was caught, so a `ProviderError` out of `terminate()` escaped to `_idle_loop`'s blanket handler and **abandoned every instance later in the iteration** — one poison box at the front silently disabled idle termination for every other box, every cycle. 76b adds a second entry point into this loop, so it does not get to build on that.

- **`set_keep_alive`'s audit line no longer over-promises.** "idle auto-termination off" was the whole truth until an instance could also carry a ceiling, which keep-alive does not lift. The audit row and the card now both say so, on the instances that actually have one.

- **A new notification kind, `instance_ceiling`, separate from `instance_idle`.** Switching off idle-spend chatter must not also switch off the warning that a box is about to be terminated. The warning fires once per instance on a **fixed** 600s lead (90% of 30 days is three days of nagging; 90% of 70 minutes is seven minutes of notice) and is suppressed entirely when the ceiling is under 2x the lead, where it would land at launch and mean nothing.

**Test coverage:** `tests/test_idle_matrix.py` is a golden fence — the pre-76b decision matrix (auto-managed, auto-managed-in-`terminating`, pinned server, pinned batch, disconnected, keep-alive, under/over timeout, no launch row, blocked termination), written and made green against the *unmodified* `_check_idle` and passing unedited afterwards; any change to it is an unintended behaviour change. `tests/test_ceiling.py` covers the ceiling: not firing when unset (the default, and the most important test in the file), firing from `launched_at` rather than activity, surviving a restart, firing through `vllm-serve` while that same task still blocks idle termination, deferring to `whisper-batch`, notifying-but-not-destroying an auto-managed job stuck in `terminating`, overriding keep-alive, honouring `TerminationBlocked` and backing off, the unreachable case, NULL/garbage/naive `launched_at`, an orphan-repaired row firing within one poll, a `ProviderError` on one box not abandoning the next, the rejection at both write paths, the card fields, mock fixtures carrying no ceiling — and one test that drives every branch that can destroy and asserts on the **kwarg** that all four calls were `force=False`.

## Phase 76c — The money on screen, and a first run that says what this is (2026-08-11)

**Context:** 76a made the spend numbers true and 76b bounded what a running
instance can cost. Neither put the number anywhere a person meets it. This
phase is the surface: a burn-down against a monthly wallet, a chart, and the
walkthrough a brand-new install gets before it is offered a GPU.

**Decided & why:**

- **The monthly budget is advisory, and that is a deliberate refusal to
  enforce.** `max_concurrent_instances` and `max_hourly_spend_usd` are RATE
  ceilings the orchestrator checks before any provider call. `monthly_budget_usd`
  is a different kind of number: a cumulative wallet, reconstructed from the
  launches Manifold started, and therefore a **lower bound by construction**
  (an instance started from the provider's own console has no launch row and
  is invisible to it). **Alternatives:** enforce it in `_guard_capacity` beside
  the rate guards, or enforce it behind an opt-in "hard stop" flag. **Why not:**
  blocking a launch on a number we know is short refuses work without
  protecting the wallet, and it would decide from our own database — exactly
  the class of evidence `_guard_capacity` deliberately distrusts when it
  fetches `list_instances(fresh=True)`. A third guard that fires late and
  non-deterministically is spend theatre. So the budget warns loudly, in the
  burn-down, in a notification at 50/80/100%, and in copy on both the Settings
  field and the panel that says outright it does not block a launch.
  `test_a_monthly_budget_never_refuses_a_launch` pins it: 12x over the wallet,
  the launch is still admitted on the rate guards alone.

- **The projection answers "if I leave this running", not "what will I spend".**
  `projected_month_end_usd` and `exhausted_on` extrapolate the CURRENT burn to
  the month boundary. **Alternative:** extrapolate past spend linearly
  (month-to-date / days elapsed x days in month). **Why:** the linear version
  answers a question nobody asks and is wrong in both directions — it
  under-reports on the day you start a big run and over-reports for a week
  afterwards. The burn version answers the actionable one ("at this rate the
  budget runs out on the 13th"), and with nothing running it reports
  month-to-date unchanged, which is correct rather than pessimistic. Nothing
  is projected past the month boundary, because the wallet resets there.

- **The chart is hand-rolled SVG, and it is bars.** No charting library: the
  bundle ships inside a Tauri desktop app, everything else here (telemetry
  sparklines, progress bars) is drawn the same way, and the two dependencies
  already installed and unused are argument enough against adding a third.
  What it needed that `Sparkline` could not give is a real domain — that helper
  hardcodes 0-100 because it draws percentages, and money has no ceiling — so
  this one computes a "nice" axis maximum and labels it. **Bars rather than a
  line:** a line implies a continuous quantity sampled over time, but spend is
  a sum per bucket and an empty bucket is a true zero, not a gap to interpolate
  through. Hit areas are full bucket height, because a $0.02 bar is one pixel
  and otherwise unhoverable.

- **Onboarding cannot offer a demo BUTTON, so it offers a command.** Mock mode
  is decided when the backend process starts: it swaps every client, uses a
  different database file, and deliberately refuses to boot when the real
  database still has a live launch. A "Try the demo" button would therefore
  restart the backend and could leave the user with no backend at all, in the
  exact situation the mock-isolation guard exists to protect. The walkthrough
  shows the command instead and explains why it is a command. **Alternative:**
  a frontend fixture layer that fakes demo data client-side — rejected, because
  a dashboard that renders invented dollar figures is precisely what 76a spent
  its whole budget removing.

- **The walkthrough sets a spending cap before it offers a GPU.** Step three is
  the guardrails, not an afterthought in Settings. Every user then has a real
  hourly ceiling and a budget from minute one, and meets the product's actual
  premise during setup rather than after their first surprise.

- **Onboarding state lives in `Preferences`, not `localStorage`.** localStorage
  answers differently in the desktop shell and in a browser pointed at the same
  backend, so the same install would greet you twice or never. Adding the
  section surfaced the older bug and fixed it: `PreferencesPatch` in `main.py`
  omitted `worklog`, and `model_dump(exclude_none=True)` dropped the field
  before the handler saw it, so `PUT /preferences {"worklog": ...}` returned
  **200 with the value unchanged** — a silent success on a failed write.
  `worklog` and `onboarding` are both listed now, and
  `test_preferences_round_trip_every_section` is parametrised over every
  section so the NEXT one fails in the suite instead of in production. The
  frontend has the same guard for free: `Preferences` is a total type, so
  TypeScript refuses to compile `PolicySettings`' optimistic merge until a new
  section is spread there too.

**Test coverage:** `tests/test_budget.py` — the burn-down states (unset is not
$0, 80% warns, over reports how far over rather than clamping), the projection
with and without a live burn, an exhaustion date only when it lands inside the
month, December rolling into January, the budget never refusing a launch while
genuinely 12x over, `/spend/summary` reporting it, the negative-value clamp,
the notification toggle existing, and the every-section preferences round trip.
Full suite 723 passing; dashboard builds clean.

## Phase 77 — Task dependencies: real edges, guarded (2026-08-12)

- **A DAG by construction, not by detection.** `depends_on` is settable only at
  enqueue, may only reference tasks that already exist, and is immutable after.
  That one rule makes cycles impossible without a cycle detector: a new task
  cannot be depended on by an older one, because the older one's deps were
  frozen before the new task existed. Validation is therefore id lookup plus
  status checks, no graph traversal. **Alternative:** editable deps with a
  cycle check at write time — rejected; it buys a feature nobody asked for at
  the price of a whole class of scheduler deadlocks having to be provably
  impossible instead of trivially impossible.

- **`skipped` is a first-class task status, not a flavor of `failed`.**
  `failed` says the job ran and broke; a skipped job never ran, and pretending
  otherwise poisons everything downstream of the status — runtime/cost
  annotations, the failure card's log tail (there are no logs), the worklog,
  the "reuse this failed job's error" instinct. The status sweep touched every
  enumeration: badge tones (deliberately zinc, not red — the failure is the
  parent's, and red here would double-report one root cause down the chain),
  clear-finished, the SSE terminal checks (which also carried a phantom
  `"canceled"` state that never existed), the MCP `_task_settled` helper, and
  the agent-facing docs.

- **Two gates, because there are two moments money moves.** The dispatch scan
  (`_pick_dispatchable`) holds a manual child until every parent succeeded.
  Auto-manage promotion (`_next_ready_auto_job`) holds the LAUNCH: a child
  promoted early boots a billing GPU that then sits waiting for its parent.
  The child waits on a task, not on the slot, so a younger independent auto
  job is promoted past it and nothing starves. The A(auto) -> B(auto) pipeline
  comes out of this for free: A launches, runs, syncs to the filesystem,
  terminates; only then does B launch a fresh box and read A's outputs off the
  filesystem. Zero overlap; the filesystem is the data bus.

- **Failure cascades through the settle funnel, once, loudly.** `_finish_task`
  is already the single funnel for every completion path, so the cascade hooks
  there: any non-success settles every queued dependent (transitively) as
  skipped, with the dead edge named one hop at a time. The cascade runs even
  when the settle itself is notify=False (a user cancel) — children dying is
  not optional bookkeeping. Notification stays one ping: the root failure's
  existing job_failed message gains a "Skipped downstream" line instead of N
  skip pings. The dispatch scan re-checks doomed deps as a self-healing
  backstop (a crash between settle and cascade cannot strand a child queued
  forever), and a dep whose row is missing settles as skipped rather than
  waiting for a parent that no longer exists.

- **Deleting a parent a queued child still needs is a 409, not a cascade.**
  The dependency gate reads parent rows live, so removing the row would leave
  a dangling edge. Remove-single blocks with the dependents named;
  clear-finished silently keeps such parents (clearing history must stay a
  safe bulk action, so it skips rather than errors). **Alternative:** resolve
  dep status onto the child at settle time so parent rows become disposable —
  rejected as state duplication; two copies of a status will eventually
  disagree, and the guard is two small queries.

- **Server templates cannot be dependency parents (422 at enqueue).** A server
  never exits on its own, so "after it succeeds" would mean never — a job that
  waits forever by construction, hidden inside a legitimate-looking feature.
  The error teaches the working pattern instead: server and batch coexist on
  one instance by design, so a batch job that needs a live server just targets
  the server's instance. A "run after the server is UP" edge type is real and
  deferred; it is a different edge, not a different opinion about this one.

- **The task graph now draws only real edges.** The panel previously chained
  `tasks[i-1] -> tasks[i]` in list order — two unrelated jobs rendered as a
  pipeline, an invented dependency on the same screen that was scrubbed of
  invented dollars in 76a. Edges now come from `depends_on` only, layout is
  by dependency depth (independent jobs all in column 0, no arrows), a skipped
  child's edge renders severed (dashed), and the header claims exactly what
  the panel shows. Rider fix in the same spirit: the cluster launch modal's
  burn-rate preview invented $24.72/hr when the catalog had not answered; it
  now says "rate unavailable" — never a made-up number on the screen where the
  user decides to spend.

- **Spend-route tests no longer depend on the time of day.** Two 76c tests
  placed a launch "3 hours ago" and asserted it in today's bucket — false
  between 00:00 and 03:00 UTC, which is evening PDT, which is when this phase
  ran the suite. The fixture now anchors the caller's timezone so "now" is
  local noon: same-day at any wall-clock time, and the tz plumbing gets
  exercised for real instead of defaulting to UTC.

**Test coverage:** `tests/test_task_dependencies.py` — the dispatch gate
(queued/running parent holds the child, success releases it, dep on an
already-succeeded parent is satisfied, independent tasks flow past a waiting
child), the cascade (chain skip with per-hop reasons, mixed parents, cancel
cascades with notify off, exactly one ping naming the downstream, missing-row
self-heal), the auto-manage gate (a child is never offered the launch slot
while its parent is unfinished — the spend test — a younger independent job
takes the slot past it, a doomed auto child leaves the pending scan with a
terminal lifecycle), enqueue validation (unknown/dead/server parents,
dedupe), resolution on list/get, both delete guards, skipped reaping, and the
pipeline over HTTP (ordered by timestamps; cancelled root skips the chain
with the skip in the event trail). Full suite 745 passing; dashboard builds
clean; live probe against a running mock backend confirmed the 422s, the 409
guard, the transitive cascade, and A-before-B ordering on a real dispatch.

## Phase 78 — A local API token: loopback is not authorization (2026-08-12)

- **Enforcement is conditional on a token existing; generation is gated on
  production wiring.** `Settings.api_token` comes from `MANIFOLD_API_TOKEN`
  in .env. Empty means no middleware at all — which is what keeps mock mode
  a zero-credential demo and every existing TestClient app green untouched.
  create_app mints a token ONLY on the same production test the image
  checker already uses (not mock, no injected client), persists it via
  update_env_file, and REFUSES TO BOOT (SystemExit) if the write fails: a
  real backend is never silently open, and a memory-only token would strand
  every client at the next restart. **Alternative:** enforce always and
  seed tests with a token — rejected as ~100 fixture edits for no security
  gain, and mock mode would stop being zero-setup.

- **A .env we create is chmod 600.** The generated token (and, later, the
  Lambda key the Settings page writes into the same file) should not be
  world-readable. Only on creation: an existing .env's permissions are the
  user's own business to tighten or not.

- **Pure ASGI middleware, installed inside CORS.** BaseHTTPMiddleware never
  sees WebSocket scopes (they would sail past auth) and shims streaming
  responses. Ordering is load-bearing twice: CORS must answer the browser
  preflight OPTIONS (which never carries Authorization) before auth can
  401 it, and a 401 must pass out through CORS to gain
  Access-Control-Allow-Origin — without it the :3000 dashboard reads the
  401 as a network error and the token gate never appears. Both directions
  are pinned by tests.

- **Exact-path exemptions, default deny.** The dashboard's page routes,
  their .html/.txt export spellings, /icon.svg, and the /_next/ asset
  prefix are open so the shell can render and ask for the token; every
  API route 401s, including /settings/lambda-key and /storage/files which
  live UNDER exempt page paths — the reason the list is exact matches and
  not prefixes. A route-table walk in test_auth.py asserts every non-pinned
  route refuses unauthenticated, so adding a route without thinking about
  auth fails the suite.

- **WebSockets: accept, then close(4401).** A pre-accept denial surfaces in
  browser JS as an opaque handshake failure; accepting first exposes
  close.code to clients that want it. The dashboard deliberately does not
  key on 4401 — the code is a courtesy, not a contract. Browser WS cannot
  set headers, so ?token= is accepted on WebSocket routes only; on HTTP the
  master token NEVER rides a query string (uvicorn's access log records the
  request line).

- **Downloads use single-use nonces, not the token in the URL.** The two
  <a>-style download escapes mint a ~60s single-use nonce over the authed
  channel (POST /downloads/token) and pass it as ?nonce= — the only
  query-string credential, valid for exactly those two GETs. In-memory
  store, expire on use and TTL. Deliberately NOT bound to a specific path
  this phase (boring first); binding nonce→path is the obvious tightening
  if it ever matters.

- **/v1 keeps its own scheme: proxy key if set, else the API token, open
  only when neither exists.** The OpenAI error envelope stays (SDKs parse
  {"error": {...}}). "Open when neither" preserves
  test_openai_proxy.py::test_proxy_open_when_no_key AS-IS in the harness,
  while production — which always holds a token after first boot — is
  fail-closed. The old hardcoded "manifold" OPENAI_API_KEY injected into
  hub shells died with the open proxy; shells now get the active
  credential ("unused" only when the proxy is genuinely open, purely to
  satisfy SDKs that refuse empty strings).

- **The Tauri shell hands the token over as /?token=... .** It reads the
  packaged app's data-dir .env (the same file the backend generates into,
  which exists before the port answers) and navigates once; the dashboard
  stores the token and scrubs the URL via history.replaceState. No control
  protocol, no second handshake file — a second plaintext copy with its own
  lifecycle for zero benefit. The dev-reuse branch (port already serving
  from a checkout) navigates bare and the paste gate covers it.

- **mcp.json gets a plaintext copy of the token — deliberate secret
  sprawl.** MCP clients spawn the bridge with only the config's env block,
  so claude_integration emits MANIFOLD_API_TOKEN into it when set. The
  caveat is rotation: changing the token in .env does NOT update mcp.json;
  re-run the setup. The desktop `manifold-backend --mcp` avoids the copy
  entirely by reading the app's own .env at startup. The AGY skill format
  has no credential field at all, so it now says so loudly in the emitted
  YAML (mock mode or an explicitly empty token required) instead of
  breaking silently.

- **Two existing tests had to change, both because they built production
  apps.** test_ide_attach built create_default_app() inside the suite —
  under Phase 78 that GENERATES A TOKEN INTO THE DEVELOPER'S REAL .env
  (caught live when the repo .env changed checksum mid-run; restored
  byte-identically). It now uses harness wiring. test_desktop_mcp's
  default-mode test stubs the factory for the same reason, and its
  run_mcp tests pre-set MANIFOLD_API_TOKEN so the bridge's .env fallback
  never reads the developer's file.

**Test coverage:** `tests/test_auth.py` — 401/success on a spend route
(with the launch never reaching the cloud), constant-time comparison
pinned to source, WS refusal (4401) and acceptance via header and
?token=, exact-vs-prefix exemptions, the CORS preflight/readable-401
pair, the full route-table drift guard, the nonce lifecycle (mint needs
auth, single use, TTL expiry, not a general credential), /v1 dual
credential with the OpenAI envelope, mock mode open with zero .env
writes, harness apps writing nothing, real-mode generate+persist+chmod
600, preset token respected, SystemExit on persist failure, and
presence-only /settings/status. Full suite 769 passing; dashboard builds
clean; live uvicorn probe confirmed enforcement end to end (see phase
report).

## Phase 79 — Principals: who did what, before anyone asks who may (2026-08-12)

- **Attribution before authorization.** RBAC (Phase 80) decides what a caller
  may do; that is meaningless until rows record who DID things. So this phase
  is names, threaded everywhere money moves: launches, tasks, watches, agent
  runs each carry `created_by`, and every request-driven audit row's actor is
  the resolved principal instead of a hardcoded "api"/"dashboard" guess
  (which recorded the client kind someone assumed at write time, not the
  caller - any client can hit any route).

- **Tokens resolve to names; the database stores hashes.** `api_principals`
  keeps sha256(token), never the value: the mint response is the only place
  the token exists, and a stolen table is a set of fingerprints, not
  credentials. The .env token resolves to "owner" without a row - it is the
  bootstrap credential and deliberately cannot be revoked through the API
  (revoking the recovery path locks you out of the lock). Revocation keeps
  the row: created_by columns point at names, and history outlives the
  credential it came from. Revoked names stay taken for the same reason.

- **One authorization rule ships a phase early: only "owner" manages
  principals.** Without it, any minted token could mint more, and revoking a
  leaked credential would race against it re-issuing itself. This is
  explicitly the seed of Phase 80, not scope creep: roles will subsume the
  check.

- **Chain attribution, explicitly threaded.** The auto-manage loop, capacity
  watches, and autopilot runs launch GPUs from background tasks that never
  saw a request, so `request_launch` takes `created_by` as a parameter and
  each loop passes the chain's origin: the job's creator, the watch's
  creator, the run starter's name (rebound via `bind_principal` at run-loop
  start, so a run's attribution survives however the task object was
  created). The request context (`current_principal()`, a contextvar set by
  the auth middleware) is only trusted at request boundaries. Audit actors
  for loop EVENTS stay "backend"/"autopilot": what acted vs. who it acted
  for are different columns on purpose.

- **Historical rows read as unattributed, never guessed.** `created_by` is
  NULL on every pre-79 row and on anything created while auth is off; the UI
  shows nothing rather than inventing an owner. `current_principal()` falls
  back to "api" only for audit actors, keeping open-mode history consistent
  with what those rows always said.

- **Download nonces carry their minting principal**, so the one authenticated
  GET that cannot send a header still attributes to the person who clicked.

- **A closure-local Pydantic model silently becomes a query parameter.**
  `PrincipalRequest` defined inside create_app 422'd every POST: with
  `from __future__ import annotations`, FastAPI resolves the string hint
  against module globals and a closure-local class is not there. The model
  moved to module level with the comment; the failure mode is recorded here
  because it looks exactly like a client bug and diagnoses as one.

**Test coverage:** `tests/test_principals.py` - hash-only storage and the
show-once mint; minted tokens authenticating, attributing tasks/launches, and
naming their audit rows; the owner-only management rule (403 for minted
tokens, list still open); instant revocation (401 on next request, name kept,
409 on re-revoke and on name reuse); reserved/malformed names; management as
409 when auth is off; resolver unit behavior (owner without a row,
unknown/revoked rejection, throttled last_used_at); nonce-principal
round-trip; auto-manage chain attribution at the dispatcher level; NULL on
pre-attribution rows. Full suite 792 passing; dashboard builds clean; live
probe confirmed 401/200/403 behavior, named audit actors, chain attribution,
and instant revocation against a running backend, repo .env untouched.

## Phase 80 — Roles: viewer observes, operator works, admin governs (2026-08-13)

- **The role table is closed, and closing it is the design.** Every route's
  minimum role lives in one dict (`auth.ROUTE_ROLES`); `RoleTable.build`
  walks the app's REAL route table at startup and refuses to boot over an
  unclassified endpoint. Deciding who may call a route is part of shipping
  it, enforced the same way the exempt-path list is enforced: default deny,
  and a drift that compiles is a drift that cannot happen. Matching reuses
  Starlette's own compiled path regexes, so the middleware agrees with the
  router about which route a path is.

- **Three roles, one rule above them.** viewer reads and estimates (and a
  GET that executes on the instance - sidecar diagnose - is classified as
  work, not observation: the method is not the semantics); operator does
  everything that moves money or runs code; admin touches secrets, policy,
  and credentials. Above the table: only the OWNER token mints or revokes
  admin credentials, both directions - an admin minting admins is lateral
  escalation, the exact leak mode RBAC exists to stop. Owner itself is
  always admin and cannot be demoted (the recovery path again).

- **Approving a gated action is operator, not admin.** The approval IS the
  spend decision, and spend is operator's job; making it admin would turn
  every autopilot approval into an interruption for whoever holds policy.

- **/v1 is role-gated inside its own scheme, not by the middleware.** The
  middleware passes /v1 through untouched (its 403 shape would break
  OpenAI SDK clients) but still binds the caller's identity; the proxy
  then enforces viewer-for-models, operator-for-chat in the OpenAI error
  envelope. CONTRACT CHANGE from 78: the dedicated proxy key is no longer
  exclusive - minted principals are legitimate /v1 callers now that roles
  gate them, and exclusivity locked every principal out of the proxy the
  moment a proxy key existed while buying nothing (the api-token holder
  already had full power). The proxy key remains the no-principal
  credential for pure model tools.

- **Open mode ignores roles entirely.** No token = no identities to rank:
  `current_role()` falls back to admin so neither the harness, mock mode,
  nor background loops can ever be blocked by a rank check. Role checks
  bind only where an identity was actually resolved. Unknown role strings
  rank below viewer - a corrupted value fails closed.

- **Pre-80 principals default to operator** - exactly what a minted token
  could do before roles existed: act, but not manage credentials or
  policy. No stored row gets more powerful by upgrading.

**Test coverage:** `tests/test_rbac.py` - the ranking (unknown fails closed
both ways); viewer reading but not spending/acting (403 names have and
need), viewer WS split (terminal 4403, metrics allowed); operator working
but not governing; admin governing but blocked from admin credentials both
directions while owner is not; unknown role 422; a 79-era row acting as
operator; /v1 viewer/operator split in the OpenAI envelope; the builder
refusing an unclassified route; open mode unaffected. Full suite 806
passing; dashboard builds clean; live probe walked the ladder on a running
backend (viewer 200-read/403-launch, operator 202-launch/403-govern,
/v1 permission_error envelope), repo .env untouched.

## Phase 81 — Team mode: two walls, a ledger, and a database decision (2026-08-13)

- **The network policy is judged per request, not per boot.** The backend
  cannot know how uvicorn was started, but every connection knows the
  interface it arrived on (scope["server"], the listening socket's own
  address). NetworkGuardMiddleware - installed UNCONDITIONALLY, outermost,
  because its whole job is the case where auth is NOT configured - refuses
  non-loopback requests when no token exists, and refuses plaintext
  non-loopback requests without the explicit `server.allow_plaintext_lan`
  opt-in (a bearer token on an unencrypted LAN hop is a credential
  broadcast; the opt-in exists because a Tailscale/WireGuard tailnet
  already encrypts below http). A non-IP server host ("testserver") reads
  as local: real uvicorn reports numeric socket addresses, so a hostname
  means a test client. **Alternative:** a boot-time bind check - rejected,
  the app never reliably sees its bind; per-request judgment holds under
  any launcher, reverse proxy, or multi-interface host.

- **The per-principal ceiling is a real guard in the orchestrator, judged
  against the same live baseline as the global guards.** Same
  pending-launch double-admit protection, filtered to the principal; chain
  attribution makes it bind (an auto-managed job's launch counts against
  whoever enqueued the job). The refusal names the principal, its current
  burn, its ceiling, and the fix. "owner" and legacy actors have no row
  and no ceiling; a row without a ceiling is unlimited; the advisory
  monthly wallet stays global and advisory - one enforced RATE ceiling
  per principal is legible, a per-principal monthly wallet would be four
  more numbers explaining themselves.

- **Phase 79 missed cluster attribution; 81 needed it and fixed it.**
  launch_cluster never took created_by, so cluster nodes were
  unattributed - which would have made the ceiling trivially evadable by
  launching clusters. The whole cluster is now attributed to one
  principal and judged atomically against their ceiling.

- **SQLite stays, deliberately.** Team mode is one shared backend process,
  not N backends sharing a database: behind one process, WAL-mode SQLite
  covers a small team's write rate, and every guard remains an in-process
  transaction. What would force Postgres is backend REPLICAS - which would
  also need distributed guard state, a different product. The
  Database/TaskQueue interfaces remain the swap point; deciding now, in
  writing, beats deciding implicitly by never thinking about it.

- **Spend gains the team grouping.** breakdown by="created_by", with
  pre-attribution rows reading "unattributed" - a true statement, never a
  guess - and the dashboard's "Where it went" toggles hardware/principal.

**Test coverage:** `tests/test_team_mode.py` - ASGI-level network guard
(loopback always passes; no-token network refusal; plaintext refusal
naming the opt-in; opt-in honored; TLS needs none; WS closes 4403; the
IP classifier), the ceiling refusing the crossing launch with the numbers
in the message, per-principal isolation (global guards still bind above
everyone), owner/uncapped unlimited, pending launches counting against
the ceiling, 422 on nonpositive ceilings, breakdown by principal. Full
suite 818 passing; dashboard builds clean; live probe on a REAL 0.0.0.0
bind through the machine's LAN address confirmed both walls, the opt-in,
the ceiling refusal with exact numbers, and by-principal spend; repo
.env untouched.

## Phase 82 — Policy as code: the guardrail you review in a pull request (2026-08-13)

- **policy.yaml constrains WHICH; config.yaml keeps HOW MUCH.** The numeric
  dials (concurrency, total hourly budget) are the owner's own limits and
  stay where they were. The policy file is the half a TEAM reviews:
  instance-type and region allowlists (fnmatch, so `gpu_1x_*` reads the way
  an ops reviewer expects), a per-instance rate cap, a required max
  lifetime - globally and per role. Role blocks TIGHTEN the global block
  and can never widen it: both must pass. It binds every principal
  INCLUDING the owner; the way around policy.yaml is a commit to
  policy.yaml, which is the entire point.

- **Asymmetric failure semantics, on purpose.** Missing file = fully
  permissive (a fresh install is not policied). Present-but-invalid =
  refuse to boot, unknown keys included: a typo'd `alowed_regions` that
  loaded as "no opinion" would be a hole shaped exactly like a guard.
  This deliberately breaks the config-loader convention that garbage can
  never stop the backend - preferences are conveniences, policy is a
  guard, and the two failing the same way would be the wrong symmetry.

- **Deliberately not editable from the dashboard.** GET /policy (and the
  Settings card) report what is enforced and from which file; changing it
  is an edit plus a restart. An API that could rewrite the policy would
  collapse the one property that distinguishes it from preferences: that
  every change has a diff, an author, and a reviewer.

- **Enforced in the orchestrator, before any money-side guard.** A denial
  costs nothing, names its rule and its file, and lands in the audit
  trail with the principal's name (enterprise question: who ASKED for
  the thing policy refused). Fallback instance types pass the same
  policy the requested type passed - a fallback that policy denies is
  skipped, exactly like one the budget denies. Clusters are judged
  before the cluster row is created (no ghost rows), and a
  require_max_lifetime policy honestly denies clusters until clusters
  learn lifetime ceilings - recorded here rather than silently exempted.

**Test coverage:** `tests/test_policy.py` - the pure engine (patterns,
rate cap, lifetime requirement, role tightening incl. "a role block can
never re-allow"), loading (missing permissive; nine invalid shapes each
refusing with the offending fragment named), enforcement over HTTP (the
owner denied and audited, role rules biting a minted operator then
admitting with a lifetime, region denial isolated from the
filesystem-region validation via a scratch-only launch, cluster denied
with no row left behind), GET /policy and the settings flag. Full suite
839 passing; dashboard builds clean; live probe confirmed the owner
denial naming the file, the operator lifetime rule, a compliant 202,
and a typo'd policy refusing to boot with the unknown key named.

## Phase 83 — The Foundry: recipes, not platform (2026-08-14)

- **The whole phase is three YAML files and a doc, on purpose.** Everything
  "train your own model" needs was already built by earlier phases:
  auto-manage rents-trains-syncs-terminates, depends_on chains
  fetch-then-train, the rescue saves checkpoints from a dying box, the
  ceiling/policy/budget stack binds training runs identically, and the
  estimator honestly reports no history until the first real run seeds it.
  Adding a "training platform" module would have duplicated all of it.
  **Alternative:** a dedicated training API/UI — rejected until the Forge
  wizard (planned Phase 85) proves recipes alone are insufficient.

- **The robot-arm story leads because it is the honest from-scratch.** A
  desk-cleaning arm needs a policy network (~50-80M params) trained from
  random weights on the user's own demonstrations — genuinely "from
  scratch," hours on one A10, a few dollars. An LLM is the wrong tool and
  the doc says so. The walkthrough is executable by someone with NO robot
  (public pusht dataset), because a doc that requires hardware to follow
  is an ad.

- **Defaults are the cheap path.** nanogpt-pretrain's default run costs
  under a dollar and ends by SAMPLING from the model it trained — proof of
  life as generated text in the job log. The serious multi-hour pretrains
  are documented script-run recipes, not bundled defaults: a template whose
  default costs $100 is a trap, not a recipe. Same instinct: the doc leads
  with a steps=2000 proof run (~$0.30) before the full 100k.

- **Public bases only; version drift stated, not hidden.** smolvla-finetune
  pulls only the public lerobot/smolvla_base, so no secret-injection
  plumbing was built for gated models (script-run's .env convention already
  exists for those). The LeRobot image tag floats and its CLI moves: the
  loader's drift warning stays on both lerobot templates, the pinned
  pytorch tag keeps nanogpt warning-free, wandb is disabled explicitly (an
  unattended job must never sit waiting on a login prompt), and the doc
  tells users exactly where a flag-rename failure will surface and how to
  fix it. Exact CLI flags get re-verified against the image at each
  real-run gate; the golden render tests pin whatever the gate proves.

**Test coverage:** `tests/test_foundry_templates.py` — all three load
through the mount jail with no ports and no network; dataset templates
require exactly one parameter (nanogpt requires zero: the cheap path needs
no decisions); golden renders (from-scratch ACT invocation with wandb off,
smolvla pulling the public base, nanogpt cloning-training-sampling with
the pinned image); the drift warnings present on exactly the floating
images; and the walkthrough's pipeline shape over HTTP — gpu-smoke chained
to lerobot-act via depends_on against a mock instance, held-then-ordered,
rendered command and declared outputs verified in the job log. Real-GPU
gate pending (one A10, pusht, steps=2000, ~$0.50): it doubles as the
phase-74 subagent smoke test and the auth-stack shakeout.

## Phase 83 gate — what one real A10 taught, $0.92 all-in (2026-08-14)

The first real-hardware session since the auth stack landed, and the
Foundry's proving run. Everything below was learned live and encoded the
same hour.

- **The headline worked**: 2000 ACT steps from random weights on pusht,
  22 steps/s on an A10, checkpoints at 1000/2000 on the persistent
  filesystem, $0.04 of compute for the proof run - which extrapolates the
  full 100k run to ~$1.60, under the doc's original estimate even at the
  corrected $1.29/hr price. Task cost annotation, telemetry verdict
  ("peak VRAM 1.7/22 GB" - an A10 is generous for ACT), created_by=owner
  on the launch row, and the rescue hook finding zero unpersisted files
  (checkpoints were already safe) all behaved on real hardware.

- **Every failure was drift, and every fix is now code.** huggingface-cli
  was renamed hf (doc snippet now uses the rename-proof python API);
  lerobot's module path died in favor of the lerobot-train entry point;
  --policy.device is gone (auto-selected); current LeRobot DEFAULTS to
  pushing trained models to the Hub and its validation demands a repo_id
  for it (templates now pin push_to_hub=false + a local repo_id - an
  unattended job must never publish weights as a side effect). Flags in
  the templates are now the set proven against the live image's --help,
  and the golden tests pin exactly that.

- **`user: root` exists because the LeRobot image drops to uid 1001**,
  which can neither use the root-based HF cache nor write the NFS bind
  mounts - checkpoints died on permission. The knob accepts ONLY "root":
  it exists to undo an image's USER directive, not to become an identity
  switch; the security boundary stays the mount jail. Docker's default
  (root) is what every other bundled template already assumes.

- **Auth/attribution/adoption shakeout passed in passing**: first real
  boot generated the token into the real .env (breadcrumb = path only),
  bare requests 401, the generated token 200s, a backend restart
  re-adopted the live instance mid-session, and the phase-77 cascade
  fired for real (failed fetch -> training skipped, never half-run).

- **Two findings filed, not fixed on the meter.** (1) The bundled
  vllm-serve template has drifted: the current vllm-openai image's
  entrypoint consumes the template command as ARGUMENTS, so the python -c
  bootstrap lands in vllm's -c/--compilation-config; a pinned v0.6.3
  image fails the same way, so the repair is an --entrypoint knob or a
  command rework - local work, not meter work. (2) Consequently the
  phase-74 subagent-dispatch-over-real-forward smoke REMAINS OPEN; it
  needs the serve repair first. Minor notes: sidecar idle memory fields
  read None on a real A10, and files/list returned an empty shape where
  find showed files - both cosmetic, both logged.

Total session: ~43 minutes of instance time, $0.92, one instance,
terminated with the safety hook's blessing.

## vllm-serve repair — two bugs, one hiding behind the other (2026-08-14)

- **The entrypoint knob exists because images have opinions.** The current
  vllm-openai image's ENTRYPOINT is effectively `vllm serve`, so the
  template's `python3 -c <script>` command arrived as vllm's own
  arguments and `-c` landed in --compilation-config (proven at the real
  gate; a pinned v0.6.3 failed identically, so this was never a
  latest-tag regression). `entrypoint:` on a template forces the binary;
  validated to a single token because flags belong in `command`. Both
  serve templates now set `entrypoint: python3`.

- **Behind it hid an argv shift that made model_id the string
  "manifold".** Commit 8c34a79 (the Gemini-era feature drop the original
  audit existed for) prepended a stray token to both serve templates'
  argument lists while their scripts unpack from sys.argv[1:] - so every
  parameter bound one slot off, and the server would have tried to serve
  a model named "manifold". No test ever caught it because every test
  asserted the RENDERED STRING, and the string contained all the right
  fragments in all the wrong positions.

- **The fix for the test gap is tests that EXECUTE the bootstrap.**
  tests/test_serve_templates.py extracts each template's embedded script
  from the loaded yaml and runs it with the real argv protocol and a
  stubbed os.execvp, asserting the FINAL command the container would
  exec - model binding, lora and speculative branches, sglang's module
  path. Rendered-string goldens catch drift in the docker line; executed
  bootstraps catch drift in what actually runs. Both classes are now
  covered, and the 851-test suite passing UNCHANGED around this repair is
  the measure of the old gap.

- **Not yet re-verified on hardware.** The repair is mock- and
  unit-proven; a real serve (and with it the phase-74 subagent smoke,
  still the one open audit book) needs ~$0.30 of A10 time and a user-
  approved gate. sglang's inside-container --host 0.0.0.0 stays: the
  renderer's 127.0.0.1-only port publish is the jail, per the
  long-standing doctrine on that line.

## Mini-gate: the serve repair verified live, and phase-74 closed (2026-08-14)

~25 minutes of A10, ~$0.35. The repaired vllm-serve template served
Qwen2.5-0.5B-Instruct on real hardware: the bootstrap's own log line
shows `--entrypoint python3` in the production docker invocation, the
model reached ready through the managed forward, `/subagents/dispatch`
returned a real chat completion over the live SSH forward (THE phase-74
smoke, the last open item from the original audit), and the OpenAI proxy
round-tripped real inference under the api token's role gate. Teardown
exercised terminate-under-a-running-server; the hook found nothing
unpersisted and the box died clean.

One new finding, filed: the first serve attempt hit a DISPATCH-TOO-EARLY
race - the job started seconds after SSH connect, before the NVIDIA
container runtime finished coming up, so torch saw 0 devices inside the
container while host nvidia-smi was fine. The gpu-ready preflight checks
the HOST's CUDA state, not container passthrough; it should probe
`docker run --gpus all` visibility (or retry engine-init class failures
once) for jobs dispatched within the first minute of a connection.

Running total for the two real gates: ~$1.27, every audit book closed.

## Phase 84 - Distill v2: teacher, judge, scorecard (2026-08-14)

- **Recipes again, not a platform.** The whole distillation upgrade is two
  new template files, one modified one, and a single POST route. Curation
  and evaluation are jobs, so they inherit everything already built:
  depends_on chaining with skip-on-parent-failure, the mount jail, the
  budget/ceiling/policy stack, the rescue on termination, the cost
  annotation, the audit trail. **Alternative:** a "distillation service"
  module owning the pipeline end to end - rejected for the same reason as
  Phase 83. It would have re-implemented five subsystems to gain a progress
  bar, and every guard would have needed a second implementation.

- **Teacher-agnostic through a base URL, not a backend proxy.** llm-synthesize
  and llm-judge take `teacher_base_url` / `judge_base_url` and dial it
  themselves from inside the container. **Alternative:** route teacher calls
  through the backend's brain registry, so the dashboard's model picker
  would list them - rejected. The backend runs on the user's laptop; the job
  runs in a datacenter. Proxying would have put a laptop on the critical
  path of a thousand GPU-side requests, and would have made the backend a
  credential holder for a key that belongs on the instance. The rule the
  templates document instead is locality: the teacher must be reachable FROM
  THE INSTANCE, so a served model and a public API qualify and a laptop
  Ollama never can, whatever the UI implies.

- **API keys ride the user's own .env, because parameters are public.** The
  dispatcher writes the fully rendered docker command into the job log
  (dispatcher.py:1044), which is persisted and shown on the job card. Any key
  passed as a parameter is therefore echoed verbatim and stored in SQLite, so
  all three templates copy script-run's `env_file` convention instead: a
  KEY=value file on the persistent filesystem, sourced by the shell before
  python starts. `teacher_base_url` and `judge_base_url` additionally refuse a
  query string or a `user:pass@host`, which is the other way a key reaches
  that log line. Manifold never sees the key at all.

- **Curation is its own job, not a flag on synthesize.** llm-judge reads a
  synthesized file and writes `scored-<name>.jsonl` (evidence) and
  `kept-<name>.jsonl` (the training set), both back into `synthesized/`
  because that is the only dataset directory axolotl-finetune mounts.
  **Alternative:** a `min_score` parameter on llm-synthesize that filtered
  inline - rejected for three reasons. Generation and judging want different
  models (a judge that is also the teacher grades its own homework, which the
  template warns about by name), the score histogram is the artifact that
  teaches a beginner what their data is actually worth, and re-judging with a
  different threshold must not cost a second generation pass. Separating them
  also means a failed judge run leaves the generated data intact.

- **The holdout is deterministic and is capped at 50%.** Every Nth GENERATED
  row (not every Nth input row, so input failures cannot make the split
  lumpy) is written to `eval-<name>.jsonl` keeping the teacher's answer, so
  llm-eval grades against it later without paying to generate it twice.
  `holdout_pct` is bounded 0-50 and the job FAILS if either half comes out
  empty: a 100% holdout starves the trainer and a holdout that rounds to zero
  rows makes the scorecard print a meaningless 0%, and both are silent.

- **The config generator returns for REVIEW and can never train.** POST
  /distill/config asks a brain for an axolotl YAML, validates it, and hands
  it back as text. It writes no file and starts no job; saving is the
  existing upload route and training is the existing axolotl-finetune job,
  both human actions. **Alternative:** save-and-queue in one click - rejected
  outright. axolotl EXECUTES that config on the GPU box, so validation is a
  security boundary and not a lint: an allowlist of top-level and per-dataset
  keys, `trust_remote_code` refused by name, `base_model` restricted to the
  vetted student shelf, `datasets[0].path` required to EQUAL the file the
  user named (a glob would sweep in the held-out `eval-*.jsonl` and train the
  student on its own exam), `output_dir` confined to the writable mount, and
  anchors/aliases refused because a size cap alone does not stop an expansion
  bomb. A model wrote the file; a human reads it before it runs.

- **One seam, plus one static catalog read.** `GET /student-presets` is a
  second route, taken deliberately: the shelf of small open bases is how you
  CHOOSE a student, and a catalog that only arrives with the first generated
  answer is a catalog nobody can use. It mirrors GET /model-presets exactly
  (three lines, lazy import, viewer role). The seam that does work is still
  the single POST.

- **llm-eval loads the student in-process, and the VRAM arithmetic is in the
  template header.** transformers from the merged weights on the filesystem,
  not a second vllm-serve. **Alternative:** serve the student and compare two
  endpoints - rejected: one server per instance is a standing rule, a
  scorecard run is a batch job rather than a service, and a served student
  would need the card that the teacher is already holding. vLLM takes 90% of
  the GPU by default, so on a 24GB A10 a live teacher holds ~21.6GB and a 3B
  student beside it is a guaranteed OOM. The default path avoids the
  collision entirely: teacher answers are already stored in the holdout file,
  so the recommended run happens after the teacher is stopped, with
  `student_device=cpu` as the documented slow escape hatch.

- **The scorecard says what it is.** A judge picks blind between the two
  answers with the student at position A on even item indexes and B on odd,
  which cancels position bias and NOTHING else. Ties are a third outcome
  rather than folded into wins; `judge_model`, `teacher_model` and
  `judge_is_teacher` land in scorecard.json; and an equal judge and teacher
  print a warning above the headline number. It is a preference score from
  one model, not a benchmark, and the template and the doc both say so.

- **The chain is the batch tail; the teacher server is bound with Run on.**
  depends_on refuses a server parent ("a server that never exits on its own:
  'after it succeeds' would mean never"), which is correct and stays.
  synthesize -> judge -> finetune -> merge chains up front; the teacher is
  started separately and the batch jobs are pointed at that instance with
  target_instance_id. llm-eval only joins the chain when there is no local
  server to collide with, i.e. when teacher and judge are both APIs.

- **llm-synthesize's compatibility guarantee is behaviour, not bytes.** The
  advertised "byte-for-byte backward compatible" is not achievable and was
  not claimed: every declared parameter always renders, so four new ones
  append four quoted args to the docker command. What IS guaranteed is that
  defaults reproduce the old behaviour exactly. The mechanism: new
  parameters are only ever APPENDED, and the script reads them as
  `sys.argv[n] if len(sys.argv) > n else default`, so no existing slot moves.
  env_file forced the one structural change: the old
  `bash -c 'exec python -c "$PYCODE" "$@"' manifold` had no shell step in
  which to source anything, so a prologue now runs inside the same
  single-quoted wrapper (env_file is the LAST positional, which is why the
  prologue reads the last argument rather than $1). The env var stayed named
  PYCODE so test_pipeline.py keeps addressing it.

- **The `manifold` token is bash's $0, and belongs to `bash -c` alone.** This
  is the mechanism behind the bug fixed the day before this phase, recorded
  here because three new templates copy the pattern. `bash -c SCRIPT [name
  [args...]]`: the first operand after the script is assigned to $0 (the
  shell's name for its own error messages), and only the ones after it become
  $1, $2. So in llm-synthesize's wrapper the literal `manifold` is padding,
  and dropping it would silently eat the first real parameter. Commit
  8c34a79 cargo-culted the same token onto vllm-serve and sglang-serve, which
  have NO bash wrapper at all (`entrypoint: python3`, command starting at
  `-c`): python's -c consumes no argv0 operand, so `manifold` became a real
  argument, every parameter bound one slot off, and model_id was the string
  "manifold" for a month. Rule, now testable: the token appears after
  `bash -c '<script>'` and nowhere else.

**Test coverage:** the bundled registry loads clean with all three templates
(targeted runs: tests/test_templates.py, test_serve_templates.py,
test_foundry_templates.py, test_pipeline.py, test_template_quoting.py = 51
passed; test_mcp.py, test_rbac.py, test_auth.py = 51 passed, so the MCP
import allowlist and the closed ROUTE_ROLES table both still hold; the
dashboard builds clean). All three templates declare no `ports:`, so none is
misclassified as a server and all are legal chain links. distill.py's
validator was exercised against a stub brain over TestClient (fenced and
unfenced YAML, prose, unknown envelope, and sixteen rejection paths incl.
trust_remote_code, off-shelf base, glob path, held-out path, traversal, and
an alias bomb). The template scripts were executed for real against a
loopback stub OpenAI server after being rendered through a real shell, which
is the two-class rule the vllm-serve repair established: golden renders catch
drift in the docker line, executed scripts catch drift in what actually runs.
**Open, stated plainly:** those harnesses were throwaway, so permanent tests
for llm-judge and llm-eval (including CASES entries in
test_template_quoting.py and a floating-tag warning assertion for llm-eval's
axolotl image) are still owed; llm-eval's transformers calls have only run
against stub torch/transformers and need a real-hardware gate;
estimates.DEFAULT_MINUTES has no entry for the two new templates, so their
estimate degrades to the 15-minute fallback; and the STUDENT_PRESETS repo ids
are curated but not verified against the HuggingFace API the way
MODEL_PRESETS were. No real-GPU run has priced this loop, so every cost
figure in docs/distill-your-own-model.md is marked unverified arithmetic
except the $1.29/hr A10 rate.

## 2026-08-14 — Phase 84 shipped green and broken; what the verifier found

**What happened.** Phase 84 was merged to `main` on the strength of 919
passing tests and a clean dashboard build. Both adversarial verifiers then
returned FAIL. Neither had been read before the merge — that was the process
failure, and it is the one worth remembering: *green tests are evidence about
the tests, not about the product.* One test actively pinned a bug as correct.

**The four that mattered**, each found by EXECUTING the thing rather than
reading it:

1. **llm-synthesize could exit 0 with a zero-byte training file.** With an
   unreachable teacher every record died in the per-record `except`, the loop
   carried on, and the job went green. The only gate lived inside
   `if hold_every:` — so the DEFAULT path (holdout_pct=0) had no gate at all.
   Nothing failed until axolotl choked on the empty file an hour and a GPU
   later. The gate now sits outside the holdout branch.

2. **llm-judge scraped scores out of its own reason field.** A reply of
   `{"score": 0, "reason": "answered in 8 words"}` fell past the range check
   into a `re.search` over the raw text, scored **8**, and was **kept** — the
   one guard the template exists for, inverted by an incidental digit. Valid
   JSON is now answered from its `score` field alone. The prose fallback
   survives only for a reply that IS a number: digit-scraping read "worse
   than 10 others, I give it 2" as a 10. Prose now goes unscored, which drops
   the row rather than fabricating a verdict for it — the safe direction for a
   curation guard, and a deliberate tightening.

3. **llm-eval published `match_rate_pct: 0.0` when it had graded nothing.** An
   unreachable judge produced a scorecard indistinguishable from a student
   that genuinely lost every round, and exited 0. The rate is now `null` with
   a nonzero exit when `n_graded` is 0; the card is still written because its
   per-item replies are how you find out why. The test asserting the old
   behavior as "the honest output" was rewritten — it is the clearest example
   in this repo of a test that made a bug permanent.

4. **The dashboard Distill panel was dead on first click.** `DistillConfig`
   was declared with three invented field names (`config_yaml`/`student`/
   `notes`) against a backend returning `{"config": {yaml, base_model, ...}}`,
   so every field read `undefined`: the YAML pane rendered empty and Copy
   copied "undefined". It typechecked perfectly, because the type was wrong at
   both ends. The panel also posted `student` where the backend reads
   `student_model` (silently dropped) and omitted the required `dataset`
   (a 422 whose array-shaped detail rendered as a stringified array). Fixed by
   taking the field names from the backend verbatim, and `detailToMessage` now
   flattens FastAPI validation arrays for *every* route, not just this one.

**Also fixed:** a JSON `null` answer became the truthy string `"None"` and was
graded as if the teacher had written it; a hand-supplied `judge_model` skipped
the only reachability check, so a dead judge was discovered *after* torch
imported and a multi-gigabyte student loaded onto a billed GPU (now a
one-token confirm); `DEFAULT_MINUTES` had no entry for llm-judge, llm-eval or
lora-merge, so all three costed out at the 15-minute fallback; a fractional
judge score truncated (8.7 → 8) instead of rounding; the holdout summary read
"every 2th generated row"; and the reviewed `output_dir` is not binding —
axolotl-finetune's `--output_dir` FLAG overrides the YAML key, so the review
panel now prints the job parameter you must set to match, as an advisory.

**Still open and deliberately not fixed here:** llm-eval's transformers calls
have still only run against stub torch/transformers, and STUDENT_PRESETS' repo
ids are curated but unverified. Both need the real-hardware gate.

## 2026-08-14 — Phase 85: the model comes home

**Quantize on the instance, not on the laptop.** The merged student is a
directory of f16 safetensors; its Q4_K_M GGUF is roughly a third the size.
Converting on the box means the download is the small file, over a link
already being paid for, and the user's machine needs no torch, no CUDA and no
llama.cpp build. It is CPU work on a GPU box, which is only wasteful if you
boot for it — chained onto the instance that just merged, it is a couple of
minutes on a machine already running. *Alternative rejected:* pull the
safetensors and convert locally, which moves 3x the bytes and imposes a
Python/ML toolchain on a user whose whole reason for using Manifold is not
having one.

**`entrypoint: bash` and `user: root` on the template.** llama.cpp's `full`
image ships `/app/tools.sh` as its ENTRYPOINT, which dispatches on flags like
`--convert` and would consume the command as its own arguments — the exact
shape of the vllm-serve bug one image over. `user: root` is defence against
an image update adding a USER directive, since the .gguf is written to the
NFS mount that a uid-1001 process could not touch (the LeRobot lesson).
Neither knob is new; both existed because earlier gates burned a run.

**A backend pull route, not the browser download.** The existing download
route hands bytes to the browser, which puts them wherever the browser puts
things. The installer needs to *find the file again*, so the pull writes into
DATA_ROOT/models and the install reads from there. A file in ~/Downloads is
one Manifold can only talk about. Written to `.partial` and renamed on
completion, so a dropped transfer never leaves a plausible model behind.

**Ollama over a bundled runtime.** Shipping an inference server would mean
owning llama.cpp builds for three platforms. Ollama and LM Studio already do
that, and the payoff is that installing costs *zero new brain code*:
`127.0.0.1:11434` is already a probed local endpoint, so an installed model
turns up in the picker as `local:ollama/<name>` on its own. Absent Ollama the
feature degrades to "here is your file and the command", never a dead button.

**The Modelfile is one line.** `FROM "<path>"` and nothing else. A GGUF
converted from a HuggingFace model carries its own chat template in its
metadata; a TEMPLATE line guessed here would silently override a correct one,
and the symptom — a distilled model that babbles — reads as "distillation
failed" rather than "Manifold added a wrong prompt format".

**Testing:** the executing-script doctrine extends from `python -c` to
`bash -c`. The template's real script is run by a real bash with PATH shims
standing in for `convert_hf_to_gguf.py` and `llama-quantize` that record the
argv they were handed, so a shifted parameter fails loudly rather than
rendering plausibly. The routes are tested against a fake `ollama` on PATH,
so the suite passes on a machine that has never installed it and never
creates a model on one that has.

**Unverified until the real gate:** the pinned image tag actually converting a
Qwen student, and whether the chat template survives into GGUF metadata. Both
are hardware questions; neither can be answered in mocks.

## 2026-08-14 — The real A10 gate for Phases 84 + 85: $1.83, five findings

One A10 (gpu_1x_a10, $1.29/hr, us-east-1), the whole chain end to end:
30 seed records -> synthesize with a live Qwen2.5-3B teacher (24 rows + 6
held out) -> judge (22 kept, 2 dropped, 0 unscored) -> a brain wrote the
axolotl config -> train a Qwen3-0.6B LoRA (28 steps, 22s, loss 2.3 -> 0.2)
-> merge -> scorecard (student matched or beat the teacher on 3 of 4) ->
quantize to Q4_K_M (1137 MiB -> 379 MB) -> pull home -> install into Ollama
-> **the distilled student answered "Low Angle" as a brain in the picker.**

Everything below was invisible to 968 passing tests.

**1. An empty Ollama took down /brains entirely (500).** A freshly installed
Ollama with no models answers `{"object":"list","data":null}`, and
`.get("data", [])` does not default when the key EXISTS holding null - so
the probe iterated None and raised. That route is the brain picker, the
chat, Autopilot and the distill panel at once. Phase 85's own docs tell
users to install Ollama, so this feature created the conditions for its own
outage. Fixed by validating the BODY, not just the status code.

**2. `entrypoint: bash` + a command starting `bash -c` double up.** docker
execs ENTRYPOINT + COMMAND, so it ran `bash bash -c '<script>'`, where the
second `bash` is read as a script FILE: "cannot execute binary file", exit
126. The payload must start at `-c`, exactly as the serve templates do
under `entrypoint: python3`.

*The doctrine failure matters more than the bug.* The executing test ran
the extracted script under its own `bash -c` - proving the script was right
while saying nothing about how it gets invoked. **Executing the script is
not enough; the test must execute the ENTRYPOINT + COMMAND concatenation
the container actually runs.** The harness now renders the real docker
command, splits it as a shell would, and runs entrypoint + trailing args.
It also passes `template.env` the way docker's `-e` does, without which the
embedded fixer silently no-opped as an unset variable.

**3. The merged model's tokenizer is not portable between images.** The
trainer writes `extra_special_tokens` as a LIST of token strings; the
transformers inside the llama.cpp image wants a MAPPING and dies on
`.keys()` before conversion starts. Three of six shelf presets are Qwen3,
so this is the common path. Fixed without touching the user's model: the
script builds a directory of SYMLINKS to it and replaces only the one
offending link with a corrected real file.

**4. The teacher must be stopped before training.** Predicted exactly by
the Phase 84 gate agent, and confirmed live: vLLM holds ~21.6 GB of a 24 GB
A10, and `axolotl-finetune` died with `CUBLAS_STATUS_ALLOC_FAILED` before
its first step. Stopping it freed the card (0 MiB of 23028) and the same
config trained in 22 seconds. Now a warning in the doc at the step where it
bites, not only in llm-eval's header.

**5. A reasoning student returns an empty answer on a small token budget.**
Qwen3 emits a `<think>` block first; our student thought for ~90 words
before answering, so a short budget stopped it mid-thought and returned
`content: ""` with `done_reason: length`. That reads as "the distillation
failed" when the model is correct - it answered "Low Angle" given room.
Documented, with the advice to prefer a non-reasoning base for short-label
tasks. Also fixed: `POST /models/install` returned
`local:ollama/<name>` while the picker lists `local:ollama/<name>:latest`.

**Verified and NOT a problem:** the chat template survives conversion
intact - Ollama parsed the student's `<think>` blocks into its `thinking`
field, which only works if the template metadata came through.

**Known and unfixed:** the pull runs at roughly 0.6-0.7 MB/s over SFTP
(379 MB took about nine minutes). Fine for a 0.6B student, painful for a
3B one; the chunked `sftp_read` is the place to look. Also, a client
disconnect does not cancel a pull - the backend finished writing and
renamed the file correctly, which is the behaviour we want, but it is
undocumented.

## 2026-08-14 — Pre-launch audit: the pull could terminate the box it was pulling from

A six-agent audit ahead of the public launch post. The CI break has its own
entry above; these are the rest, in the order they matter.

**A model pull over ~1.2 GB was guaranteed to fail, delete itself, AND
terminate the paid instance.** The Phase 85 pull streams the whole file in
one request and only called `dispatcher.touch_activity` AFTER the last byte
landed. The idle timer defaults to 30 minutes and the transfer runs at
0.6-0.7 MB/s, so anything past roughly 1.2 GB tripped it mid-flight: the
instance was torn down under the download, the `.partial` was deleted by the
error path, and the user had paid for a boot and got nothing. A 7B student
(~4.4 GB Q4_K_M, ~113 minutes) could never be pulled at all. Three walls sat
at exactly the same 30-minute mark - the idle timeout, the dashboard's client
budget, and nothing else - so the failure read as a network problem rather
than a self-inflicted teardown. The gate on 2026-08-14 only passed because a
0.6B student is 379 MB, comfortably under the cliff.

Fixed by touching activity INSIDE the loop, throttled by bytes (32 MiB)
rather than chunks so the cost stays flat if the chunk size is tuned later,
and by raising the dashboard budget to four hours - a client timeout that
cannot fit the largest model on the shelf reports a false failure while the
backend is still working. The underlying 0.6-0.7 MB/s (sequential 64 KiB
request-response round trips in `sftp_read`) is still open and is the real
fix; this makes the slow path survivable rather than fast.

**An invented price survived on the one screen where it matters most.** The
cluster launch panel's Est. Burn Rate correctly says "rate unavailable"
before the catalog loads, but the GPU-type dropdown right above it still
carried hardcoded "$24.72/hr" literals in its fallback options. Half the fix
had been applied and the other half missed, on the screen where a user
decides to spend. Names only now.

**Two things a stranger would have hit immediately**, both from following
our own words: `docs/mcp-setup.md` shipped the author's absolute home path
inside a JSON block captioned "with YOUR absolute repo path", so a
copy-paste gives you a directory that does not exist; and the launch post's
quickstart omitted `cd backend`, `uv sync` and `npm install`, so pasting it
into a fresh clone produced `ModuleNotFoundError: No module named 'app'`.
The README was correct all along - the post had drifted from it.

**A number in the post had no receipt.** It claimed a "$1.01 verification
day ... per its own spend page", and $1.01 appears nowhere in this repo:
the documented figures are $0.92, $0.35 and $1.83. In a post whose thesis is
rigorous self-auditing, and which explicitly invites readers into
DECISIONS.md, an uncorroborated dollar figure is the one error that cannot
be afforded. Replaced with the itemised $3.10 the file actually backs.

**Added `.github/workflows/test.yml`.** Until today the only workflow ran on
tags, which is precisely why a broken lockfile survived three weeks. The
suite and the dashboard build now run on every push, and `npm ci` (never
`npm install`) is the step that proves the committed lockfile is installable
by someone who is not the author.

**Still open:** `releases/latest` is a 404 while `docs/desktop-build.md`
tells you to share that URL, and the only downloadable artifact is a stale
July prerelease - cutting a fresh tagged release is now unblocked because CI
is green, but publishing one is the owner's call. The dispatch-too-early GPU
race is still open (the readiness probe checks `nvidia-container-cli`, not
`docker --gpus`). The single-shot file-download route touches activity once
before streaming and so shares the pull's old shape for very large files.

## 2026-08-14 — Pre-launch audit, second pass: the claims and the last mile

**A false claim in the honesty paragraph.** The launch draft said "GCP
support is experimental". `backend/app/providers/gcp_provider.py:109`
describes a provider "whose live API is not wired up yet": the catalog
degrades to empty, liveness raises ProviderUnavailable, and every write
raises ProviderError. "Experimental" implies something a reader could try.
It launches nothing, and saying so belongs in the one paragraph where a
reader extends trust in exchange for candour.

**The README's 90-second quickstart began with a command most readers do
not have.** `uv sync` was step one, and the file contained no install link,
no prerequisite section and no Node version anywhere. Two auditors
independently reproduced `sh: uv: command not found`, exit 127, from a
fresh clone - the most likely first-run stumble for an arrival from a link,
landing before they see anything work.

**`/releases/latest` is a 404 and `docs/desktop-build.md` told you to share
exactly that URL**, asserting it "always resolves to the newest tag". It
resolves to the newest NON-prerelease release, and this repo's only release
is a prerelease, so the documented link is dead. Corrected with the caveat
rather than the assertion.

**Stale under-claims, all in tracked public files.** README said "430+
tests", CONTRIBUTING said "480+"; the suite is 973. These are UNDER-claims,
so there was no honesty exposure - but a project whose pitch is rigour
should not be casually wrong about its own strongest credential.

**`sftp_read` was latency-bound, not bandwidth-bound.** It requested 64 KiB
per round trip, and asyncssh only pipelines a read LARGER than the
negotiated block size (261120 against OpenSSH). So every chunk was one full
round trip: 0.6-0.7 MB/s measured against a real instance, which is what
made a 379 MB pull take nine minutes. Raised to 4 MiB, where asyncssh
parallelises; an auditor measured ~9.7 MB/s on the same path and proved the
ranged-download contract byte-identical (same request count, matching
sha256), which matters because the MCP `download_file` tool depends on it.
Memory stays bounded at one chunk per transfer: every consumer writes each
chunk out before asking for the next.

**estimates.DEFAULT_MINUTES was missing 7 of 19 templates**, including
lerobot-act and nanogpt-pretrain - the two the docs headline - all silently
costing out at the 15-minute fallback. This is the identical defect the
Phase 84 verifier fixed for llm-judge/llm-eval, reintroduced for Phase 83's
and 85's templates. Cluster templates get None (they run until stopped)
rather than a number nobody can stand behind.

**KNOWN FLAKE, pre-existing and now visible.**
`test_blocked_termination_notifies_once_until_the_files_change` (Phase 76b,
untouched since a5aa626) fails roughly one full-suite run in three, and
passes every time in isolation and in small groups. The test asserts exact
OS-ping counts while the app's background loops are live under
`TestClient`'s lifespan, so it is racing something. Adding CI today made
this visible rather than causing it - but on a public repo it now means an
occasional red build, so it needs a real fix (making the test deterministic
rather than loosening the assertion, since the exact count IS the property).

## 2026-08-14 — Removing what the AI agents made up

**Three vendor-integration modules were deleted: `agy_integration.py`
(Google Antigravity handshake), `openclaw_adapter.py` ("OpenClaw & Hermes
Agent Protocol"), `claude_integration.py`.** 222 lines. Nothing in
`backend/app/` imported any of them - the single apparent reference in
`auth.py` was a COMMENT naming an emitter that never ran. The only tests
were three that imported a module and asserted it returned its own
hardcoded values; they exercised nothing about Manifold and were deleted
with it. `claude_integration.py` wrote `~/.claude/mcp.json`, a path Claude
Code does not read.

These are the kind of thing an agent produces when asked to "integrate"
with something it has only heard of. Keeping them was the worst possible
choice for this repo specifically: the project's public claim is that AI
agents wrote much of it and the roadmap came from auditing their work, so
inert invented integrations sitting in `backend/app/` are the first thing
a sceptic finds and the strongest available argument that the audit was
rhetoric. The five real tests in `test_agent_handshake.py` - the
`/agent/handshake` routes and the context manager's TTL and eviction -
stay.

**Eleven startup WARNINGs became one INFO.** Every bundled template with a
floating image tag logged its own warning line at load, so the first thing
anyone saw from the product was eleven consecutive WARNINGs before the
first INFO - during the 90-second demo the README promises, that reads as
a broken install. The condition is real and still reported (one line
naming all eleven templates); the per-template detail moved to DEBUG.

**Mock mode no longer demands a credential it invented.** Token auth was
installed whenever a token existed, and real mode MINTS one and persists it
to `.env` - so a single accidental real-mode start permanently gated the
zero-credential demo for that clone. Now keyed on `not mock`. This is safe
by construction rather than by assertion: mock mode has no cloud client, no
spend and no secrets to protect, and `NetworkGuardMiddleware` is installed
unconditionally, so an untokened backend still refuses every non-loopback
caller. Both halves are pinned by tests - mock with a token set stays open,
real mode with a token still 401s.

## 2026-08-14 — The safety-hook flake: reproduced, narrowed, NOT fixed

`test_blocked_termination_notifies_once_until_the_files_change` fails about
one full-suite run in three and never in isolation. Written up because the
dead ends are the expensive part, and because CI (added today) will surface
it as an occasional red build on a public repo.

**The exact failure**, captured by looping the suite until it reproduced:

    assert len(blocked_pings()) == 2
    AssertionError: assert 1 == 2

So the SECOND OS ping is MISSING - the one that should fire after the user
"saves" one of two unsaved files and the unsaved SET therefore changes.
It is a missing notification, not a duplicate, which rules out the obvious
reading (a retry firing an extra ping).

**Ruled out, each by experiment rather than by argument:**

- *Background retry loops.* The obvious suspect: `TestClient` runs the app
  lifespan, so the idle and auto-manage loops really do retry blocked
  terminations underneath the assertions. Parking `_idle_loop` and
  `_auto_manage_loop` did not help; parking ALL SIX loops (`_task_loop`,
  `_idle_loop`, `_watch_loop`, `_telemetry_loop`, `_auto_manage_loop`,
  `_adopt_loop`) still failed 2 runs in 4 - the same rate. The scaffolding
  was reverted rather than left in place looking like a fix.
- *Stale unsaved state.* An instrumented replay of the exact sequence
  (block, three retries, trim the file list, block again) produces both
  pings every time. `terminate` calls `rescue` fresh, `rescue` reads the
  sidecar live, and the mock returns `list(self.unpersisted)` - no cache
  anywhere on that path.
- *A notifier cooldown.* There is none. `NotificationCenter.notify` records
  and pings unconditionally; `notify_once` is a different method this path
  does not use.

**Still live, unconfirmed:** `notify()` wraps its whole body in
`except Exception -> log and return None`, so a transient failure inside
`create_notification` would drop a ping silently and look exactly like
this. Three full-suite runs with ERROR logging captured did not reproduce
it, so this is a hypothesis, not a finding. If it IS the cause, the bug is
larger than the test: a notification the user needs would be lost in
production the same way, and the blanket except is worth narrowing.

**Not fixed - QUARANTINED.** CI (added the same day) went red on it twice
in three pushes, which on a public repo is a worse signal than no CI at
all, and it would have gated every future push behind a coin flip. So the
test carries `@pytest.mark.xfail(strict=False)` with the whole diagnosis in
its reason string. It still RUNS and still reports (XPASS when it passes,
XFAIL when it does not), so the evidence keeps accumulating; it just stops
blocking. `strict=False` is deliberate: a real fix should surface as an
XPASS to be noticed and removed, not as a new failure.

Loosening the ASSERTION was rejected outright - the exact count is the
property under test (one ping per distinct unsaved set), and a test allowed
to drift proves nothing. Quarantining a test while saying so is honest;
weakening one until it passes is not.

## 2026-08-14 — Phase 86: the hardware ladder (know your hardware)

**What:** `GET /gpu-guide` and a disclosure inside the launch form, right
under the GPU picker: every GPU type the provider offers, from a single
A10 to the 8x B200 node, each with what it is FOR, when to step up, what
fits on it, and the live price. Picking a rung fills the form field, so
learning and acting are one motion.

**The two rules it is built on**, both scar tissue from this same day:

*Data comes from the provider, words come from here.* Every number in the
guide is either passed through from the same catalog call /instance-types
serves (price, VRAM parsed from the provider's own description string,
capacity) or labelled arithmetic on those numbers. There is no price
literal in gpu_guide.py for a price change to strand - and a test enforces
that at the source level by refusing any dollar literal in the module. The
test caught its own module's docstring quoting the old cluster-screen bug
by amount; the docstring now tells the story without the number, which is
the rule working.

*Arithmetic is labelled as arithmetic.* "Serves ~30B at 4-bit" is VRAM
math, not a measurement, so every response carries the exact formula in
`fits_basis` and the UI prints it. The honesty rule for money (exact or
labelled) extends to capability claims.

**Alternatives rejected:** a static docs page (goes stale, and it is not
where the decision happens); putting the prose in the dashboard (then the
MCP/API surface never sees it, and prose in TSX is untestable); deriving
good-for text from model-fit calls per model (right tool for "does THIS
model fit", wrong shape for "what is this card for").

**Curated families:** A10, RTX 6000, A6000, V100, A100 40/80, GH200 (with
the ARM-host warning - the templates' images are x86), H100, B200. A card
the file has never met still gets true numbers: price passthrough, VRAM
parsed, fits arithmetic, and an honest "no curated notes yet" - never
another family's prose, never a dropped row. Multi-GPU rungs all carry the
one-box truth: tensor parallel for serving, and Manifold clusters
coordinate separate machines, not distributed training.

Also in this change: hn-post.md's stale counts corrected against measured
reality (over 970 tests, 37 MCP tools, ~50k tracked lines - the old "13k"
undercounted by 4x), and a README paragraph pointing at the guide.

## 2026-08-14 — The H100 gate: $2.00, three receipts and one honest miss

One gpu_1x_h100_sxm5 ($4.29/hr, us-south-2, Somnora-South colocated),
launched with a 2h lifetime ceiling. Manifold's own budget guard refused
the launch first - $4.29/hr against the $4.00 guardrail - which is the
guard binding its author's agent exactly as designed; the ceiling was
raised to $5.00 for the authorized gate and restored to $4.00 at teardown.

**1. The dispatch-too-early race fix held at T+0.** gpu-smoke was
dispatched the same second the SSH connection came up - the exact window
that killed the mini-gate job - and succeeded: the new probe's final stage
(`docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L`) held dispatch
until a real container could see the GPU. One clean pass cannot prove the
race extinct (it is a timing window), but the probe now exercises the
exact path that fails, which the two host-side checks never did.

**2. The pull fixes verified live, with an honest number.** A 2,048 MB
file pulled home completely (renamed only at the last byte) while
idle_seconds sampled 2-10s throughout - before the touch fix that counter
would have climbed to 1,800 and terminated the box mid-transfer.
Throughput: ~3 MB/s sustained cross-country. That is 4.5x the old 0.65
MB/s, and NOT the 9.7 MB/s the loopback benchmark promised - RTT to
us-south-2 is real, and the transfer still awaits each 4 MiB chunk in
sequence (asyncssh parallelises within a read, not across reads).
Cross-chunk pipelining is the next rung of this fix and is filed, not
claimed.

**3. The H100 ladder rung has a receipt.** Qwen2.5-7B fp16, single
stream, 256-token generations through the whole real path (vLLM behind
the managed SSH forward): 178/165/168 tok/s, median 168. Recorded in the
hardware guide's H100 note with its date, as a measurement - the fits
numbers beside it remain labelled arithmetic.

Termination clean (rescue hook ran, nothing unsaved), zero orphans, test
files removed from both ends. Gate total per the spend page: $2.00.
Running total for all real-hardware gates: $5.10.

## 2026-08-14 — The Launch Swarm dialog was trapped inside its own card

Reported from a screen recording: opening "Launch Swarm" showed a
horizontal sliver of a dialog inside the Elastic GPU Clusters card, and
scrolling made it disappear. Unusable.

**Cause, one line of CSS.** The panel is
`relative overflow-hidden ... backdrop-blur-md`. An element with a
`backdrop-filter` (like `transform`, `filter`, `perspective` or a
`will-change` naming them) becomes the CONTAINING BLOCK for its
`position: fixed` descendants. So the dialog - correctly written as
`fixed inset-0` - was positioned against the panel instead of the
viewport, and then `overflow-hidden` clipped it to the panel's box.
Measured in a real browser: `backdropFilter: blur(12px)`,
`overflow: hidden`, and the dialog sliding 140px when the page scrolled.

**Fix: a portal, not a style tweak.** Deleting the blur would have fixed
this one card and left the trap armed for the next component to walk into
- and this bug is invisible to every check the repo had, because `tsc` and
`next build` both pass while a dialog is unreachable. `ModalPortal` renders
through `createPortal` to `<body>`, so the dialog is no longer a descendant
of anything in the page and no ancestor styling can position or clip it,
whatever gets added to those cards later. It also owns the things every
modal needs and none should re-implement: Escape to close, backdrop click,
and a scroll lock on the page behind (scrolling under the old dialog is
what made it "disappear"). The dialog itself gained
`max-h-[calc(100vh-2rem)] overflow-y-auto` so a tall form scrolls ITSELF on
a short window rather than putting its buttons off-screen.

Hydration is detected with `useSyncExternalStore`, not
`useEffect(() => setMounted(true))`: the dashboard is a static export, so
the portal target does not exist at prerender time, and the effect version
schedules a cascading render that the lint rule correctly rejects.

**The check is real.** `dashboard/e2e/modal-portal.mjs` drives a headless
Chromium: opens the dialog, asserts it is not a descendant of the panel,
that its box fits the viewport, that it does not move when the page
scrolls, that the page behind is locked, and that Escape closes it. It was
run against the PRE-FIX component and FAILED 5 of them - a check that
cannot fail proves nothing. Now a CI job (`modal`).

Two things learned while writing it, both worth keeping: run it against the
static export, because `next dev` refuses cross-origin asset requests from
127.0.0.1 (bundles 403, React never hydrates, clicks silently do nothing,
and it looks exactly like a broken fix); and wait for framer-motion's
entrance to settle before measuring, or the animation's own tail reads as
scroll movement - the first "failure" on the fixed build was my
stopwatch, not the product.

**Only ClusterPanel was affected.** Onboarding and TokenGate also use
`fixed inset-0`, but their blur is on the fixed element itself (which does
not trap it) and both mount near the root, so they were left alone.

## 2026-08-14 — The Google toggle was showing Lambda's catalog under Google's name

Caught by the owner: flipping the provider toggle between Lambda and
Google Cloud changed nothing - same GPUs, same prices, same availability.
The dashboard has sent `?provider=` since the toggle appeared, and
`/instance-types` accepted no parameters at all, so every answer was
`lambda_client.list_instance_types()` regardless. In a product whose rule
is that a number on a spend screen is provider data or absent, relabelling
one provider's numbers as another's was the worst available bug - worse
than the stub itself, whose own design notes say "an empty catalog says
exactly that". The intent was right and the route never asked.

Fixed by routing both `/instance-types` and `/gpu-guide` through the
provider registry: Lambda keeps its original field-complete path
(unchanged days after launch on purpose); any other provider's catalog is
serialized from its own `CloudInstanceTypeSpec`s; unknown providers 422
naming the registered ones. Real-mode GCP therefore shows an EMPTY catalog
- the truth - and the launch form says why in an amber banner ("Manifold
cannot list, launch, or bill GCP machines... Lambda is the working
provider"). Mock mode shows the mock GCP catalog (a2/g2 machines), which
is now visibly DIFFERENT from Lambda's - the two lists disagreeing is how
a demo proves the seam is real. The hardware ladder follows the toggle and
refetches on change, because a cached ladder from the other provider is
the same mislabelling one component over.

Pinned by tests: real-mode GCP catalog == {}, the guide follows the
toggle, and an unknown provider is refused by name.

Known cosmetic gap, deliberately not half-fixed: in mock mode the REGION
dropdown still lists Lambda's regions under the GCP toggle (regions are
not provider-scoped yet). That belongs to the real GCP phase, where zones
replace regions properly.

## 2026-08-15 — Phase 87: Google, for real

**What ships:** `RealGCPProvider` implemented against google-cloud-compute
over ADC; a curated shelf (gcp_catalog.py) of a dozen machine shapes from
a $0.54/hr T4 to the 8x H100 a3 node, intersected at request time with ONE
live acceleratorTypes.aggregatedList call for zone availability; launches
on Ubuntu 22.04 with the SAME cloud-init rider Lambda boots (a new driver
block guarded by `command -v nvidia-smi` no-ops where drivers exist);
GET /gcp/quota and a launch-form strip showing GPU quota BEFORE the click;
provider-scoped /regions; ProviderCapacityError so GCE resource-pool
exhaustion retries exactly like Lambda capacity while quota errors fail
with the console link and metric name in the message.

**The decisions:**

- *ADC, never a pasted key.* `gcloud auth application-default login` is a
  browser OAuth into the user's own Google account; the SDK resolves it
  natively and Manifold never sees a credential - the CLI-brains rule
  applied to a cloud. Service-account files remain the headless fallback
  via GOOGLE_APPLICATION_CREDENTIALS. Auth expiry is a NORMAL state and
  maps to the one command that fixes it (hit live while building: the
  owner's 21-day-old ADC token had expired, and the raw RefreshError
  leaked through before the mapping existed).
- *Curated shelf x live zones.* GCE has no "GPU types with prices" list;
  inventing one dynamically means inventing prices. The shelf is code
  (reviewable, dated), availability is Google's own answer, and prices
  carry price_basis on every entry - the money rule extended to a second
  provider. An entry whose accelerator appears nowhere is shown out of
  capacity, never guessed.
- *Labels are the ownership boundary.* Every launch carries
  manifold=true and every list/get/terminate filters on it, so the
  reconcile sweep can never adopt - and terminate can never name - a VM
  Manifold did not create. In a project that also runs the owner's other
  workloads, this is a safety rule, not a convenience.
- *One instance id, no zone memory.* GCP ids are the instance NAME;
  list/terminate find the zone via aggregatedList, so backend restarts
  need no state Lambda rows do not already have.
- *Quota is a product surface.* Fresh projects hold ZERO GPU quota, which
  blocks first launches more often than anything code does. The form
  shows the number before the click; the refusal links the request page
  and names the metric.

**What the suite caught before the gate could pay to:** GAPIC's
aggregated_list does not promote `filter`/`project` to keywords - the
TypeError from the bare-keyword call read as a transient provider outage
and silently vetoed connection reaping (test_reconcile caught the
behaviour change). Request objects everywhere now.

**Awaiting the paid gate (blocked on a human browser step):** both gcloud
logins on this machine have aged out, so live verification stops at
"the error tells you exactly what to run". After `gcloud auth login` and
`gcloud auth application-default login`: free reads (live catalog zones,
real quota numbers), then - quota permitting - one g2-standard-4 L4
(~$0.71/hr listed) through launch -> driver install -> gpu-smoke ->
terminate. If quota is zero, the gate becomes proving the refusal chain:
the form's warning, the launch error's console link, and the request
flow. Compute API enablement on somnora-dev-01 also awaits that login.

## 2026-08-15 — The GCE gate: $0.18, the chain proven, three lessons encoded

One g2-standard-4 (1x L4, $0.71/hr listed) in us-central1-a, launched
through the guarded backend with a 1.5h ceiling, terminated clean, and
Google's own instance list confirmed empty afterwards. First real dollars
on the second provider: $0.18.

**Proven live:** the ADC auth path (after the owner's browser re-login);
the Compute API enable; the live catalog joining the curated shelf to 44
real zones for the L4; quota through the product (NVIDIA_L4_GPUS 0/16 -
this project has real quota, so the full launch could run); launch ->
boot -> managed SSH connection into a GCE box; and finally
`docker run --gpus all` printing "GPU 0: NVIDIA L4" from inside a
container - the exact path every Manifold job takes.

**Lesson 1: never pin a driver series.** The guessed 570 had no module
build for the running kernel while 535/565/580/595 all did - and the
meta-package fallback installed modules for the NEXT kernel, loadable
only after a reboot nobody asked for (modprobe: FATAL, silently
swallowed by `|| true`). The block now discovers the newest series with
prebuilt modules for `uname -r` exactly, with DKMS as the last resort.
Verified by repairing the live box with the discovered pair (580) and
watching the L4 appear.

**Lesson 2: group membership does not reach open sessions.** cloud-init
does `usermod -aG docker ubuntu`, but the managed connection is usually
established while the script is still running - on GCE (where the image
does not pre-add the group, unlike Lambda) that session got "permission
denied" on the docker socket forever, and every dispatched job would
have too. Fixed with an ACL on the socket, which is checked at open()
time rather than session start, applied after the docker restart that
recreates the socket. The residual: a docker-daemon restart mid-life
drops the ACL until the next boot; filed, not hidden.

**Lesson 3: the scratch-only refusal now explains itself.** gpu-smoke
mounts persistent storage, the GCE box was scratch-only, and the refusal
read "no filesystem recorded for instance ..." - correct behaviour
(Phase 39's rule doing its job) wearing an opaque message. It now names
the cause and both ways out. This also means the T+0 probe test could
not run through a template on this box - the container chain was proven
through the product's run route instead; a template-path GCE probe test
belongs to the Filestore phase, said plainly.

Also observed and filed: the instance card carries no `provider` field
(the gate's poll had to infer it), worth adding for a mixed fleet.

Manifold's first multi-cloud day ends with both providers real: Lambda
$5.10 across five gates, GCP $0.18 across one.

## 2026-08-15 — The job pipeline was showing a clipped sliver of a 6,150px column

Reported with screenshots: cards cut off top and bottom, a black rectangle
sitting over them, and scrolling made it worse. Five separate bugs, and
the live backend's own data explains the shape of all of them - 43 tasks,
41 of them with no `depends_on` at all.

**The geometry.** Independent jobs all landed in column 0, one per row, at
150px each: a 6,150px-tall column inside a 400px canvas. React Flow's
default `minZoom` is 0.5, so `fitView` could not shrink it (it needed
0.27) and silently gave up - leaving the middle band on screen. Fixed on
both sides: `minZoom={0.04}`, and isolated jobs are now GRIDDED rather
than stacked. That is honest rather than cosmetic: for a job with no
parents and no children, the x axis carries no dependency meaning, so
wrapping it into a grid states nothing false. Jobs that DO participate in
a chain keep strict `x = depth`, so "further right" still always means
"runs later".

**`fitView` is a mount-time prop, not a subscription.** The panel polls
every 4 seconds; nodes arriving later were never re-fitted. Now re-fitted
inside a rAF when the node/status SIGNATURE changes - not on object
identity, which changes every poll and would yank the viewport out from
under someone reading it.

**The black rectangle was the MiniMap**, 200x150 on a 400px canvas
(a quarter of the view) with `!bg-zinc-950` on a zinc-950 canvas. It now
appears only above 12 nodes, at 132x92, coloured by task status so a red
cluster is visible at a glance - and its background is a LITERAL hex,
because the dark theme remaps the zinc scale and `bg-zinc-900` rendered as
a light panel against the dark canvas (the trap the template editor
already documents).

**The label was untrue.** "An arrow means runs after" - the edges carried
no `markerEnd` at all, so nothing on screen was ever an arrow. They have
arrowheads now. Isolated nodes also no longer render a target handle: 41
dangling connector dots read as "these connect somehow", which is the
exact false impression this panel was rebuilt once already to stop making.

Verified in a real browser against the real 43-task backend, not by
reading the diff: every node inside the canvas (43/43), 6 columns, markers
present, minimap 5.4% of the canvas. `dashboard/e2e/job-pipeline.mjs`,
now a CI step beside the modal check. Note the harness must serve the
export on port 3000 exactly - on any other port the dashboard calls
ITSELF for the API and renders an empty graph, which looks identical to a
broken fix.

## 2026-08-15 — Phase 88: "installed" and "connected" stopped being indistinguishable

An agent in ANOTHER repo was told "Manifold is open for you to use",
found no manifold entry in its MCP registry, nothing on PATH, nothing in
~/.config, fell back to a stale hand-pasted instance IP, and lost the
session — while the app ran the whole time. Its forensic writeup is the
spec for this phase. Root cause found on OUR side: the Claude Code
registration was directory-scoped (`claude mcp add` defaults to local
scope), so from every other repo manifold read as "not installed". The
docs even said "in this project" — technically true, pragmatically a trap.

**What shipped, ranked by the writeup's own leverage ordering:**

1. **The dashboard says when NO agent has ever connected.** McpChip's
   empty state was `return null` — silent in exactly the state that
   burned the session. Zero all-time `mcp` audit rows is a knowable fact
   (the audit log is never pruned), so it now renders a dashed "no agent
   connected" chip linking to Settings → Connect an agent: live
   last-call status plus copy-able registration commands. Honesty
   constraint kept: the bridge is a stateless HTTP client, so we report
   activity facts, never a fake "connected" light. Staleness (>1h) still
   hides the chip — an agent HAS connected, quiet is noise; absence is a
   trap. Alternative considered: a real connection registry keyed by
   handshake. Rejected — it would claim liveness the stateless bridge
   cannot back.

2. **`--doctor`, self-verifying wiring** (`manifold-backend --doctor` /
   `uv run manifold-doctor`). Reports backend up (mock/real), token
   present AND accepted (presence/status only, value never printed),
   which agent configs register manifold at what scope — including the
   "every registration is directory-scoped" warning that names this
   incident's exact shape — instances running, breadcrumb present. Exits
   nonzero when an agent would be blocked. Lives in `app/doctor.py`, an
   outside-in HTTP client like the bridge; NOT wired into mcp_server.py,
   whose import allowlist (test_mcp.py) stays untouched.

3. **The discovery breadcrumb**: every backend boot best-effort writes
   `~/.config/manifold/manifold.json` — what Manifold is, the API URL,
   health-check, register + doctor one-liners. ~/.config on ALL
   platforms including macOS, deliberately: Application Support is where
   the app's state lives, ~/.config is where agents probe (the incident
   agent probed it and found nothing). Written by create_default_app
   only, so create_app stays side-effect-free for tests; no secrets;
   MANIFOLD_NO_BREADCRUMB=1 opts out. Alternative considered: a
   `manifold` CLI on PATH. Deferred — a macOS app cannot cleanly install
   to PATH without user action, and doctor + breadcrumb deliver most of
   the value free.

4. **Docs default to `--scope user`** with the incident as the stated
   reason.

Writeup item not shipped here: the stale hand-copied IP lived in the
owner's own rh3d skill files, outside this repo; Manifold already offers
the fix twice (live `list_instances`, and tailscale MagicDNS names).

## 2026-08-16 — The one state a real backend can never show you

Phase 88's "no agent connected" chip and its Settings card shipped in the
v0.2.2 installers verified by `npm run build` and nothing else. That is
exactly the failure mode this project distrusts: a typecheck proves the
component compiles, not that the state it exists for ever renders.

The state is unobservable in normal use. This machine's audit log has 251
`mcp` rows going back a month, and the chip's empty branch fires only at
ZERO rows all-time, so no amount of looking at the running product would
ever have shown it. It needed a backend with a virgin audit log.

`dashboard/e2e/agent-connection.mjs`: mock backend on a scratch
MANIFOLD_DATA_DIR, dashboard exported with `NEXT_PUBLIC_API_URL` pointing
at it, driven in real Chromium. 14 assertions, all passing - the chip
renders, links to Settings, the card states the fact in words, carries
`--scope user` and `--doctor`, the commands have Copy buttons, and then
the state FLIPS when a single mcp audit row is posted (the chip vanishes
and the live "MCP now" chip replaces it). The flip is the assertion that
matters: it proves the UI reports live audit truth, not a hardcoded
empty state.

**Two harness traps, both recorded in the file's header because both
looked like product bugs.** The export must be served on port 3000
exactly - the backend's CORS allowlist is localhost:3000 / 127.0.0.1:3000
and nothing else, so on any other port every call dies at the preflight,
`entries` stays null, and the chip renders nothing, which is
indistinguishable from the bug being hunted. And `npx playwright node
file.mjs` does not work: playwright's CLI has no `node` subcommand, so
the module must be resolvable by node itself.

**Not a bug, worth stating:** the chip renders nothing when the backend
is unreachable, because `entries` is null rather than empty. That is
correct - "no agent has ever connected" is a claim about data you have,
and an unreachable backend gives you none. Silence there, a chip only on
a confirmed empty log.

## 2026-08-16 — Autopilot's labels were exactly backwards

Reported as "Autopilot won't rent GPUs". It rents them fine: given a
compute-shaped goal it ran the whole lifecycle unattended in mock mode -
launch, recover from its own bad filesystem argument, poll to active, run
gpu-smoke, read logs, terminate with rescue. The complaint was real, but
it was three separate things wearing one symptom.

**1. Two of the goals were not compute tasks.** "Scan for tech news
highlights and synthesize a 1-sheet" has no action in the allowlist that
could serve it - Manifold cannot fetch a web page, and no GPU changes
that. The claude-brained run said so, at length, correctly. That refusal
was the product working.

**2. The local brain fabricated a result and scored green.** The only
model in the owner's Ollama is `shot-tagger:latest`, a fine-tune for
video shot tagging. As an Autopilot brain it called `list_instance_types`
with invented arguments (`region: "North America"`, `instance_type:
"Mid-Range"` - neither exists), then emitted `done` with a summary about
AI/cybersecurity/IoT news it had no way to know. Status: succeeded. That
hallucinated sentence then became the GOAL of the next run.

**3. The run that did the work was labelled a failure.** A serve goal
capped at 20 steps spent 11 of them on `wait` + poll cycles (a10 boot is
~4.5 min, then a 7B download and vLLM init) and 3 more on recoverable
errors. It ran out of turns at step 20 with vLLM just answering
`/v1/models` - one or two steps short of the test prompt and the
terminate. It was recorded `exhausted`, and it left an a10 billing.

**The fix: judge a run by what it DID.** `agent.run_effect` is pure and
computed at READ time - no migration, and it reclassifies the runs that
motivated it. An action counts only if it is in EFFECTFUL_ACTIONS
(launch_gpu, run_job, save_template, sync_outputs, terminate_instance)
AND its result carried no "error" key, because a guard rejection changes
nothing. Applied to the four real runs: all three `succeeded` rows are
`no_effect`, and the `exhausted` one is the only `acted`. The dashboard
now shows "no action taken" instead of a green badge for the first shape,
and "left an instance running" for the second.

**Deliberately not done: inferring whether the GOAL was achieved.** That
needs a judge and would be wrong sometimes in both directions. "Did this
run change anything" is decidable from data already recorded, and it is
enough to stop a fabricated summary from looking like a result.

**Also observed, not fixed here.** The idle sweep requires no running
task of any kind, and a `vllm-serve` task never exits - so an abandoned
served model is never idle, and with no max-lifetime ceiling set it bills
until someone notices. The ceiling is the guard that fires through a
server; nothing currently encourages setting one on a serve launch. Named
here as the known hole rather than left to be rediscovered on a bill.

## 2026-08-16 — Phase 90: an abandoned model server is idle

The hole named the night before, closed. Any running task used to make its
instance immune to the idle sweep, and a `vllm-serve` task never leaves
`running` - so an abandoned model server was never idle, and with no
ceiling set it billed until a human noticed. One did: an autopilot run ran
out of steps one turn short of its terminate, left an a10 serving Qwen,
and it ran for an hour ($1.29) with every guard working exactly as
designed.

**The idle verdict now pins on BATCH tasks only**, the same distinction
the ceiling has always used. A server is judged by the question that
actually defines idleness for one: is anyone using it?

- **Loading** (serving, but `/v1/models` not answering yet) counts as
  activity and RESTARTS the clock. Weights for a large model can outlast
  the idle window, and reaping a box seconds before it becomes useful is
  the worst possible moment. The window therefore runs from readiness, not
  from dispatch.
- **In use** needs no new machinery: `/v1/chat/completions`, the chat
  panel, and `/instances/{id}/run` all call `touch_activity` already. That
  is why this fix is small - the signal existed, nothing consulted it.
- **Ready and silent** for the full window is what an abandoned server IS,
  and it is now terminated through the standard flow, rescue included.

**Everything ambiguous fails safe.** No endpoint, an unreachable box, a
probe that errors or raises: all mean "leave it alone". This is the only
unattended code in Manifold that destroys a paid instance, so the bar is
not "probably idle", it is "answering and provably unused".

**A batch job still pins absolutely.** A fine-tune at 90% is destroyed by
no sweep, ready or not - the trade this project refuses to make. Server
and batch on one box: batch wins. keep-alive and auto-managed ownership
are checked before any of this and are unchanged.

**Cost of the probe:** `model_ready` is already cached (30s once ready, 3s
while loading), so a 15s idle poll adds at most one HTTP round trip over
an SSH forward that is already open.

**The golden matrix row changed, and that is stated in the file.**
`test_running_server_job_pins_its_instance` still passes - the harness has
no model client, so the probe says "not answering", and a server that is
not answering is still protected. But it no longer pins what its docstring
claimed. The real matrix (ready+silent terminates; loading, busy,
unprobeable, keep-alive, batch-beside-server do not) is
`tests/test_idle_serves.py`, where readiness is injected.

**Worth stating plainly:** the golden matrix row passed throughout this
change, for a different reason than it claimed - the harness has no model
client, so the probe says "not answering". The behaviour was really pinned
by an INTEGRATION test (test_parallel_dispatch), which failed immediately
and correctly, because there the probe answers. The unit fence went green
while the integration fence caught it: a reminder that a mocked harness
can only test the decision, never the wiring.

That integration row kept its Phase 35 intent (work on box A must not keep
idle box B alive) and changed only WHY box A survives: it is now kept alive
by being used, driving the same touch_activity path a real client does. A
second row was added beside it for the shape that cost the money - a ready
server nobody queries, reaped end to end through the app.

Alternative considered: default a max-lifetime ceiling on every launch
(`idle.default_max_lifetime_seconds`). Rejected as the primary fix - it is
coarse (a 4h default still bills ~$5 on an abandoned a10) and it changes
behaviour for every launch to work around a signal we already had. It
remains a reasonable BACKSTOP for boxes the idle sweep cannot see (an
unreachable instance is never idle-terminated by design), and is not
foreclosed.
## 2026-08-16 — Phase 91: a shell that dies says so, and says what survived

Reported as: "when I step away the app freezes, I have to kill the
terminal tab, and I lose my entire chat history with claude because my
chat isn't saved in Manifold. When I hot resume, it doesn't pick up right
where I left off."

Three separate things, and the first two were fixable immediately.

**The history was never lost.** Claude Code writes every conversation to
`~/.claude/projects/<cwd-with-slashes-as-dashes>/<session>.jsonl` on the
machine it ran on, and killing a shell does not touch those files. The
local terminal does `pty.fork()` + `execvp` with NO chdir, so its shells
inherit the backend's cwd - which is where the transcripts were, intact,
the whole time. Confirmed on the owner's machine: three conversations in
the repo directory, the newest 18.9 MB from that night.

**What actually killed the shell: `terminal_grace_seconds: 900`.** A
detached session waited 15 minutes for a reattach, then the reaper killed
its process group. The reasoning in the code was "a closed tab never comes
back" - but a FROZEN app is indistinguishable from a closed tab, and 15
minutes is shorter than a coffee break. Now 28800 (8 hours). A detached
shell holds a pty and, for an instance terminal, an SSH channel, and
nothing else; it cannot keep a GPU billing, because the idle sweep counts
terminal INPUT as activity and a detached shell produces none. The bound
exists only so a long-running machine does not accumulate dead shells.

**And the kill was silent.** No audit row, no notification - one log line
to a stdout nobody reads. In a product that will not terminate an instance
without first rescuing its files, the one destructive act that left no
trace was the one that destroyed an agent session. `on_reap` is injected
by main.py (terminal_sessions.py keeps its zero backend imports) and
writes both an audit row and a `terminal_reaped` notification, carrying
the tail of what was on screen so the record answers "what did I lose".
It reports BEFORE killing - after `kill()` there is nothing left to read -
and a callback that raises can never skip the kill.

**Reattach now explains itself.** Asking for a session id whose shell is
gone used to hand back a bare prompt: indistinguishable from "my work
vanished". Both terminals now print, into scrollback so it survives later
reattaches, that the previous shell had ended and that anything running in
it stopped. For the LOCAL terminal it also counts the Claude transcripts
recorded in that cwd and names the command: `claude --resume`. Only the
directory listing is read; a test asserts no transcript content can reach
the notice.

**The freeze itself is NOT diagnosed, and is not claimed to be.** Measured
after 23.5 hours of uptime: backend 70 MB RSS, 49 fds, 19 threads, /health
in 40 ms, /instances in 1.7 s; the WKWebView 57 MB. That rules out a slow
resource leak, and rules out nothing else - the backend's logs go to the
terminal uvicorn was launched in, so the 12:27 AM window left no record.
`scripts/capture-freeze.sh` exists to end that: one read-only command, run
DURING a freeze, that answers the only question worth asking first - are
the endpoints slow too (backend wedged), or fast while the UI is stuck
(the webview is, and the app's own 30s client timeout is firing against a
backend that answers instantly)?

Four bugs in that script's own first run, all fixed and noted in it,
because a diagnostic that lies at 1am is worse than none: an f-string with
a backslash in its expression (a syntax error before Python 3.12) printed
"(could not read)" over real data twice; `pgrep -f "uvicorn app.main"`
matched the `uv run` WRAPPER and reported its 15 fds as the backend's; and
a loose WebKit pattern reported Brave's renderers as Manifold's.

## 2026-08-16 — The notification kind that fired but could not be switched off

Phase 91 added `terminal_reaped` to `NotificationPrefs` and stopped there.
The kind fired, recorded, and pinged - and no user could turn it off,
because `NOTIFICATION_KINDS` is what `/preferences` advertises and the tuple
never learned about it. A notification you cannot silence is a worse
default than one that does not exist.

The fence that should have caught it had the right docstring and half the
assertion. `test_every_notification_kind_has_a_toggle` said it "catches the
next kind somebody adds to only one of the two lists" while checking one
direction only: every KIND has a toggle, never every TOGGLE is a kind. The
next kind went in the other list and sailed past. It checks both ways now
(`desktop` excluded by name - it gates delivery, not whether an event
notifies at all).

**Then TypeScript found the third place, and a bug that predates this.**
Completing the frontend `NotificationKind` union broke the build on
`NotificationBell`'s two `Record<NotificationKind, string>` maps - so
`budget_threshold`, shipped earlier, had been rendering its tone and label
as `undefined` in the bell the whole time. The incomplete union was hiding
it: an exhaustive Record cannot check exhaustiveness against a union that
is itself missing members. Both kinds now have a tone and a label, and both
have a Settings toggle with a hint.

Four places have to agree for one notification kind: the prefs dataclass,
NOTIFICATION_KINDS, the TS union (which drags in the bell's maps), and the
Settings list. The bidirectional test covers the first two; the type system
covers the third; the fourth is still prose in a component, which is a real
gap and named here rather than pretended away.

Verified against a live backend rather than by reading: the API advertises
10 kinds, `terminal_reaped` defaults on, PUT switches it off, and its
neighbours are unaffected.

## 2026-08-16 — Phase 92: the freeze now records itself

The freeze has been reported three times and investigated zero times, for
one boring reason: uvicorn logs to the terminal it was launched in, so
every occurrence erased its own evidence. Asked afterwards - "was the
backend actually slow, or did the browser stall?" - the honest answer was
always "no way to know now". That is not a hard bug, it is an
unobservable one, and the fix is observability, not a guess.

**The fork this answers.** The dashboard's client timeout is 30 seconds,
so "No answer after 30s (/instances)" has two opposite causes: the backend
was slow, or the backend was fine and the webview stalled and timed out
against a healthy server. Those need opposite fixes and looked identical.
Now: a `slow_request` line names the endpoint and its seconds, and the
ABSENCE of one is equally informative.

**The mechanism this catches.** If everything goes slow at once, the event
loop is blocked - one synchronous call in an async handler stalls every
request in the process, while each handler still looks innocent on its
own. A heartbeat that measures its own oversleep detects precisely that:
`await sleep(1)` returning after 9 seconds means the loop had no chance to
run for 8. One timer per second.

**Proved against a real freeze, not just unit tests.** A live mock backend
was suspended with SIGSTOP for six seconds (the closest thing to a laptop
sleep) and caught itself on resume:

    event_loop_blocked for 5.2s (slept 6.2s, expected 1.0s) -
    every request was stalled during this window

That is the line that did not exist at 12:27 AM. Normal traffic produced
zero warnings, so it is not a false-positive machine.

**Everything is best-effort and additive.** A read-only home directory
returns None rather than refusing to boot; the timing wrapper returns the
response untouched and re-raises the handler's own exception unchanged;
`setup_file_logging` is idempotent, because --reload re-runs the entry
point and stacked handlers would write every line N times. File logging
and the breadcrumb are both wired into `create_default_app` ONLY, so the
hundreds of apps the test suite builds never touch the user's log.

**And a bug in the capture script, found by running it.** With no log file
anywhere the new section printed NOTHING, which reads as "no freezes
recorded" when it actually means "I could not tell". Those are different
facts, and conflating them is how three freezes went uninvestigated. It
now says so, and names the reason (a backend older than this change).

Not claimed: a diagnosis. The freeze is still unexplained. What changed is
that the next one leaves a record whether or not anyone is at the keyboard.

## 2026-08-16 — Phase 93: the freeze had a mechanism, and it was ours

Three reports of the same thing: step away from the app, come back, the UI
is wedged. Tabs will not change, the terminal is a dead rectangle, a restart
is the only way out, and the Claude session that was running in that
terminal is gone. Phase 92 shipped the instruments to catch it in the act.
This is the cause, found by reading instead of waiting.

**It is two independent defects that produce one symptom.**

### One: polling had no in-flight guard

`usePolling` ran `setInterval(tick, intervalMs)` and `lib/api.ts` waits 30
SECONDS before it gives up on a request. Those two numbers are the whole
bug. While the backend is slow, every hook queues a fresh fetch every
interval and none of them finish, so arrivals outrun completions and the
queue grows without bound. It is an unstable queue in the textbook sense: it
does not recover on its own, which is exactly why a restart was the only
exit anyone found.

A browser opens about six connections per origin over HTTP/1.1, and uvicorn
speaks HTTP/1.1. Past six, the overflow waits in the browser's own network
queue - and the fetch behind a click on a tab waits there too, behind the
polls. "I cannot even change any of the tabs" is not a UI freeze at all. It
is a network queue, and the pile-up is what makes the next request slow
enough to deepen it.

Measured on the Jobs page against a backend stalled by 8s, over 24s:

|                              | before | after |
|------------------------------|--------|-------|
| requests issued              | 27     | 13    |
| peak in flight               | 12     | 5     |
| worst single endpoint        | 5      | 2     |
| backlog when it recovered    | 10     | 5     |
| issued while hidden (12s)    | 13     | 0     |
| reloads within 1.2s of reveal| 0      | 7     |

Ten outstanding against a limit of six is the freeze, as a number.

Two rules fix it. **One poll at a time per hook**: a tick that lands while
the previous is still out is dropped, or deferred if someone actually asked
for it - `refresh()` after a mutation still runs, at most one extra poll is
ever owed, and the queue cannot grow. **A hidden document does not poll**:
background timers are throttled and coalesced, then fire together on wake,
which is the moment the backend is slowest. Stepping away was building the
pile-up that greeted you on return. Coming back now polls once, at once.

Rejected: raising the interval (slower UI, same unbounded queue under a
stall), and lowering the 30s timeout (it exists for calls that ride the SSH
connection and are legitimately slow; cutting it would break file listings
to make a symptom quieter).

### Two: the terminal never went back for its shell

Phase 91 parked a dropped shell on the backend for 8 hours so a frozen tab
would stop costing an agent session. Nothing ever reattached. `ws.onclose`
set status "closed" and that was the end of the panel's involvement, so the
grace window was real and completely invisible: the user saw a dead
rectangle, killed the tab, and lost the conversation the parked shell was
still holding. The backend half shipped; the half a user could see did not.

The panel reconnects now, with a capped backoff and an immediate retry when
the window becomes visible again - which is the reported case exactly.

**Reconnecting turns a close code into behavior, so the backend had to
start sending one.** Three closes must NOT be returned from, and all three
used to be indistinguishable from a dropped network:

- `4410` the shell ended. Coming back would resurrect a shell the user just
  ended with `exit`, handing them a fresh prompt as if nothing happened.
- `4409` another view took this session. Coming back would steal it, kick
  the other tab, and the two would trade the shell forever.
- `4403` the origin was refused. Retrying cannot help.

Everything else is a lost socket, and the shell is parked and waiting.

Two details that only appear once a reconnect exists. `attach()` replays the
entire scrollback, which is correct after a refresh (empty terminal) and
paints a **second copy** of the session in place (full terminal), so a
reattach resets the terminal first. And `lastCols/lastRows` mean "the size
the PTY has been TOLD", which a new socket has not told it anything - left
alone, the first refit is deduped away and the shell wraps at the width it
had before the window changed.

### Both are proven by measurement, not by typecheck

`tsc` and `next build` pass on every version of this bug, and the only way
to see either defect is to watch behavior over time in a real browser. So
both get an e2e, and both were run against the code they replace:
`poll-pileup.mjs` fails 6 of 9 checks on v0.2.3, `terminal-reconnect.mjs`
fails 4 of 12.

The first run of the pile-up check passed everything while measuring
**nothing** - a static export served by a plain file server has no directory
rewrite, so `/jobs` is a directory listing, and every assertion in that file
is an upper bound satisfied by zero traffic. It asserts its own preconditions
now. That is the second vacuous test caught in three phases (the Phase 90
golden row was the first), and the pattern is the same both times: a check
whose subject never ran.

Two deliberate stubs, both stated in the files. The visibility half overrides
`document.hidden`, because headless Chromium will not reliably background a
tab. The terminal drop closes the socket from the page, because Playwright's
offline switch does not reach loopback - measured: the socket stayed open and
every assertion passed vacuously. Neither stub touches what is being tested;
Chrome's own event dispatch and network detection are not this repo's code.
The `exit` path stubs nothing at all.

**Not claimed: that this was the freeze.** It is a mechanism that predicts
every reported symptom - wedged after stepping away, tabs unresponsive,
terminal dead, restart the only exit - from code that is now fixed. Phase
92's logging stays exactly as valuable: if it happens again, the log says
whether the backend was ever slow at all, and if it was not, this was not it.

## 2026-08-16 — The notice that reported lost work that was never lost

Found by watching a browser during Phase 93's terminal work: every
brand-new dock tab opened to

    [manifold] The previous shell for this session had ended, so this is a
    new one.
    [manifold] Anything that was running in it (an agent, a job) stopped
    when it ended; see Activity for when and why.

when there had never been a previous shell. Phase 91 fed that notice on
every new session id, and a new tab always has one. So the one screen whose
entire job is being honest about lost work opened by reporting some.

Worse than a stray line: it is recorded through `feed()`, so it lands in
the scrollback and is replayed on every later reattach. The false report
became permanent for the life of the shell.

**Only the browser knows.** The backend cannot tell a fresh session id from
one whose shell it reaped - and after a restart it remembers neither, which
is precisely the case where the notice IS correct. So the client says which
it is, with `?resume=1`, and it means "I expected a shell to already be
here". Two things set it: a dock tab restored from sessionStorage, and any
reconnect after the first socket (new in Phase 93). The notice now fires
only when the client expected a shell AND the backend had to build a new
one, which is exactly when the statement is true.

Rejected: having the backend remember ids it has seen. It fails at the one
moment that matters - a backend restart kills every shell and forgets every
id, so the notice would go silent exactly when the user most needs it.

Rejected: dropping the notice. The report it answers ("I lose my entire
chat history") was real; the fix is to say it when true, not to stop saying
it.

`resumed` is read through a ref rather than passed into the effect's
dependency array. Re-running that effect tears the panel down, and its
cleanup sends `{"type": "close"}`, which really ends the shell - a prop
that only decides the wording of a banner must not be able to kill a
running agent session.

Proven both ways: four backend tests (three fail on the old behavior, the
fourth is the guard that resuming a genuinely dead session still says so),
and a browser assertion that fails against a backend reverted to Phase 91.

## 2026-08-17 — An instance says whose it is, and whether it is really idle

**Decided:** `GET /instances` carries three new things — `created_by` (which
principal launched it), `purpose` (what they said it is for), and `activity`
(the idle sweep's own verdict, with a state, a `busy` flag, and the reason in
words). `DELETE /instances/{id}` refuses an instance launched by a different
principal, and the override is `confirm_owner=<that principal>`, not `force`.

**The incident this comes from.** Three agent sessions shared this account
through one MCP token. One listed instances, found an A100 it had not
launched, and checked it every way it could: `uptime`, logged-in users,
running processes, writes to the NFS. All of them said idle. It was a vLLM
box six minutes into loading a 27B model from the shared HF cache — no users,
no obvious processes, nothing written, 30GB of VRAM held — and it was
terminated about sixty seconds before it would have served. The audit note
reads: "Verified idle before terminating: up 6 min, 0 users, no user
processes, nothing written to the NFS."

**A correction, because the first version of this entry got it wrong.** It
said that termination also cost a multi-hour extraction run. It did not, and
the mistake is worth recording because it nearly buried a worse bug. The two
boxes killed here rescued `files_found: 0` and were single-purpose and
relaunchable. The 126-workflow extraction run that died at 07:42 with retry
exhaustion had a different cause entirely, found by looking instead of
inferring: at 07:36:56 Manifold's OWN idle sweep terminated instance
4718a91f for `idle 1811s (limit 1800s)` — while its own telemetry table,
sampled every 32 seconds, recorded that same box at 36653 MiB of 40960 used
and GPU utilization of 100%, including a sample written at 07:36:57. The
model was being served over a hand-rolled SSH tunnel, so no request ever
reached `touch_activity`, and "no Manifold-visible traffic" was read as "no
work". Manifold measured a GPU pinned at 100%, wrote it down, and terminated
the instance for inactivity in the same second. That is the same error as the
agent's, one layer down and with better evidence available — see the entry
that follows this one.

Nothing in that reasoning was careless. Every question it asked, the API
answered, and every question was the wrong one.

**Why the payload, not a convention.** The list an agent sees carried
`launch_id` and nothing else about origin, so a box in use and a box
abandoned were byte-for-byte indistinguishable. Attribution existed — Phase
79 resolves a principal per request, Phase 81 built `api_principals`, and
`launches.created_by` has been a column since 79 — it just never reached the
one view everybody reads. The alternative was asking six sessions to each
remember to call `get_launch_status` per instance before acting. Conventions
that must be independently rediscovered by every reader are not guards.

**Why `activity` is the interesting half.** Phase 90 already taught the idle
sweep the exact distinction that was missed: a server not yet answering
`/v1/models` counts as ACTIVITY, precisely so a 70B downloading for 40
minutes is not reaped at minute 30. The dispatcher computed that verdict
every sweep, used it for one decision, and discarded it. Readers got
`idle_seconds` and reconstructed the judgment by hand from shell commands.
So the sweep now records its reasoning and `activity_status()` hands it out.
It is a cache, deliberately: answering "is it loading?" live means probing
the instance, and this feeds a list the dashboard polls every few seconds.
Each entry carries its age so a stale verdict can be recognised.

`busy` is the FACTUAL question (is work loaded and running here), not the
policy question (may Manifold reap this). A serving box that has been quiet
for a while is `busy: true` and still subject to the idle timeout; the
arithmetic stays visible in `idle_seconds`/`timeout_seconds`. Conflating the
two would have produced exactly the original bug in a new field.

Unknown is its own answer. An unreachable box, and an instance no sweep has
judged yet, both report `busy: null` — never `false`. "No evidence of work"
is not "evidence of no work", and that inference is the whole bug.

**Why `confirm_owner` and not `force`.** `force` means "burn it, I accept the
data loss" and skips the rescue entirely. Had it also waived ownership, the
single call for taking another principal's box would have been the one call
that destroys their unsaved files without looking. Two different admissions,
two different keys. `confirm_owner` follows `delete_filesystem`'s
`confirm_name`: you can only supply it by reading the record first, and a
guard you can clear without looking is a guard that gets cleared without
looking. The refusal returns the owner, the purpose and the override, because
a refusal that withholds whose box it is sends the caller back to try again
rather than to ask.

**What is deliberately NOT guarded.** The idle sweep and the ceiling call
`terminate()` too, and they pass no caller. They act for the system, not a
principal; had they inherited one, idle auto-termination would have silently
stopped working the moment a second token was issued — the product's central
feature, disabled by a safety feature. `caller` is opt-in for that reason,
the same way `request_launch` takes `created_by` explicitly.

An instance with no recorded owner is not guarded either. NULL `created_by`
means adopted, or launched before this shipped; refusing on an unknown owner
would teach callers to pass `confirm_owner` reflexively, training away the
pause the guard exists to create.

**Inert until team mode is on.** With one shared token every launch and every
caller resolve to the same principal, so nothing changes for a single-user
install. The guard starts protecting when per-principal tokens are issued.
That is a configuration step, not a code one, and it is the user's to take.

Proven both ways: 22 tests, 18 of which fail against the code they replace.
The 4 that pass on both sides are the regression guards — own-box
termination, the unattributed box, and the sweep never being ownership-checked
— and they are the ones that would catch this guard being over-applied.

## 2026-08-17 — A GPU at 100% is not idle, whatever Manifold saw of the traffic

**Decided:** Before the idle sweep terminates a box, it consults the GPU
telemetry Manifold is already collecting. Any sample above
`idle.busy_util_pct` (default 10) within the idle window defers the reap,
restarts the window, and writes one audit row. `set_keep_alive` joins the MCP
tool surface as the manual override.

**The evidence, from two of Manifold's own tables.**

```
audit_log          2026-08-16T07:36:56  backend  idle_termination
                   4718a91f... idle 1811s (limit 1800s)

telemetry_samples  07:36:57   36653/40960 MiB   util_pct 100
                   07:36:23   36653/40960 MiB   util_pct 100
                   07:35:51   36653/40960 MiB   util_pct 100
```

Manifold sampled a GPU pinned at 100% with 36GB held, wrote it down, and
terminated the instance for inactivity in the same second. A 126-workflow
extraction run failed at 07:42 with retry exhaustion, six minutes after its
endpoint vanished.

`touch_activity` is called by jobs, the terminal, the chat panel and the
OpenAI proxy — everything that goes THROUGH Manifold. That box served a model
over the user's own SSH tunnel, so nothing ever reached it. "No traffic we
can see" became "no work happening": the same inference an agent made about a
loading box the same night, one layer down, with better evidence available
and unread.

**Why this narrows the reaper rather than loosening it.** The distinction
matters because "make the reaper more reluctant" and "stop the reaper killing
boxes at 100% util" sound like one request and are not. A genuinely abandoned
box reads near-zero utilization and is still terminated on schedule — the
Phase 90 case, the one that pays for this product, pinned by four tests here.
What this removes is only the case where the box is provably working and the
sweep cannot see why.

**Why a window, not the latest sample.** Utilization is instantaneous and
spiky: the instance above read 100, 100, 0, 100, 100, 0 across six
consecutive samples *while serving*. A rule reading the newest sample would
have reaped it on roughly half of all passes — a coin flip on someone's job.
The question asked is "did any sample show work during the period we are
calling idle", over exactly that period.

**Why peak and not mean.** One busy card out of eight is a working box. The
mean is the idle-SPEND figure, where under-reporting busyness is the safe
direction; here it is the reverse, and a mean would let seven idle cards vote
a real job to death.

**Why VRAM is not consulted.** A loaded model sitting at 0% is precisely the
abandoned server Phase 90 was written to reap: it holds 30GB forever and
answers nobody. Protecting on memory would undo that and rebuild the
hour-long bill. Utilization is work; VRAM is only residency.

**What this deliberately does not cover,** recorded so nobody trusts it
further than it goes. A CPU-bound phase — CUDA extension builds, weights
streaming off NFS — shows little GPU utilization, so a long *setup* is not
protected; a second project's 15-25 minute detached bootstrap has exactly
that shape. Neither is a box whose telemetry never arrives, where there are
no samples at all. In both cases the sweep behaves as it did before. This
only ever ADDS protection on positive evidence of work.

That is also why `peak_util_since` returns the sample COUNT alongside the
peak. "No samples" and "samples, all zero" are opposite findings — no
evidence versus evidence of no work — and collapsing them into a bare peak of
0 would have rebuilt, inside the fix, the exact inference the fix exists to
remove.

**The money backstop is untouched.** Nothing here bounds a job that stays
busy forever; the max-lifetime ceiling is checked before the idle verdict,
never defers to a server, and remains the only guard that applies to a box
doing real work. A test pins that a ceiling still kills a box at 100%.

**`set_keep_alive` on the MCP surface.** The escape hatch was recommended to
two agent sessions three times before anyone checked whether they could call
it: the route and the dashboard switch had existed since Phase 5, and the MCP
server never got a setter. An override an agent cannot call is not an
override. Its docstring states the billing consequence and names the ceiling
as the backstop, because a tool that only says "this keeps your box alive"
is a tool that leaves boxes alive.

Proven both ways: 12 tests, 6 of which fail against the code they replace.
The other 6 are the regression guards — abandoned reaped, loaded-but-idle
reaped, below-threshold reaped, stale samples reaped, no-telemetry unchanged,
ceiling still fatal — and they are the ones that would catch this being
turned into a licence to bill.

## 2026-08-17 — What the GPU-utilization gate does not cover, in the words of the lane it fails

**Recorded because the gap is structural, not incidental.** The idle sweep now
spares a box whose GPU shows work (see the entry above). The session running the
Red Hope 3D lane took its whole run apart afterwards and produced the sharpest
statement of what that still misses:

> the shape of the exposed job is not exotic. It is "provision an env, then use
> the GPU" — the normal opening of every batch either of us runs, and the quiet
> half is always at the front, before any burst exists to spare it.

That is the important sentence. The gate is evidence-based, and evidence
accumulates *after* the risky window rather than during it.

**The measured case.** A TRELLIS.2 bootstrap: stage 4 of 6 alone — flash_attn,
flex_gemm, cumesh, o-voxel — ran CPU-and-ninja bound at `build procs: 5` with the
GPU polled four times and never above 0%. It fit inside the 1800s window only
because the 16 GB model download collapsed to 37 seconds off a warm NFS cache.
On a cold cache, that stage plus the download exceeds the window, the gate finds
nothing above the bar, and the box is reaped mid-provision. Nothing in the
telemetry would have hinted at it, and the person hitting it would blame the box.

By contrast the same lane's actual work — thirteen bakes at ~3 minutes each,
peaks of 64% and 97% between 0% troughs — held the window comfortably. The gate
spares real GPU work on merit. It is provisioning it cannot see.

**Why the fix is not "also protect a quiet new box".** Three reasons, and none of
them is that the gap does not matter:

- A blanket grace period after first connection is a licence to bill for a box
  that boots, does nothing, and is forgotten — the failure Phase 90 exists to
  prevent, reintroduced at the front of the lifecycle instead of the back.
- The honest existing answer is per-launch: `idle_timeout_seconds` sized to the
  job, or `set_keep_alive` around the provisioning stretch. Both are explicit,
  both are already there, and both put the decision with whoever knows how long
  their bootstrap takes.
- Guessing "this box is probably still provisioning" from boot age is the same
  species of inference — reasoning from a proxy instead of evidence — that this
  whole sequence of entries exists to remove.

So the gate stays narrow and this stays documented. What would change the
calculus is a signal that is actual evidence of provisioning rather than a proxy
for it: the sidecar already reports processes, and a build running under the
job's own working directory is a fact rather than a guess. That is a larger
change than tonight's and it is not made here.

**The operational advice, until then:** size `idle_timeout_seconds` to cover the
cold-cache bootstrap, not the warm one. The warm number is the one you will
measure and the cold one is the one that kills you.

## 2026-08-17 — Manifold reports its own death, and deliberately cannot cure it

**Decided:** A new `backend/app/liveness.py` that observes, classifies and
says — `up | lagging | wedged | app_gone | backend_died | unknown` — plus a
tombstone (`backend_started` / `backend_stopped` audit rows) so the next boot can
tell a quit from a death. Exposed as `manifold-watch`, folded into
`manifold-doctor`, and summarised in one sentence the MCP bridge hands any agent
that gets ECONNREFUSED. **It never restarts, kills or starts anything.**

**The incident, and the wrong turn.** The desktop app stopped at 23:21:25 and
came back at 23:26:56 — 331 seconds — while a $1.99/hr A100 billed and five MCP
bridges got connection-refused. Nobody was told; another agent session found it
by being blocked and asking a human.

Then the diagnosis went wrong, and that is the more useful half. No crash report,
no jetsam record, the machine never slept (`pmset`: *Total Sleep/Wakes since
boot: 0*), and the log stopped mid-line with no shutdown marker — so it read
exactly like a silent crash, and hours went into hunting one. It was almost
certainly a normal quit: `desktop.py`'s parent watchdog calls `os._exit(0)`,
which bypasses the FastAPI lifespan, and its only message goes to stdout rather
than the log. **A deliberate quit and a silent crash were indistinguishable in
the record.** That is the defect. Not that the app stops — it is allowed to stop
— but that stopping leaves no trace and announces nothing while paid work depends
on it.

A first pass at the same log also concluded a *three-hour* outage, by reading
`manifold.log` and never noticing `manifold.log.1`. A full gap scan over both
files (76,724 stamped lines) finds exactly one gap over 45 seconds, and it is
331s. Rotation is not an edge case in this codebase; it is the thing that
produced the wrong answer twice.

**Why a reporter and not a supervisor.** An auto-restarter was the obvious fix
and three independent attacks killed it:

- It would have fought a user pressing Cmd-Q. Tonight proves the deliberate quit
  is the common case, not the rare one.
- **A restart reseeds `dispatcher.last_activity`.** A restart loop therefore
  pins the idle countdown at zero and silently disables idle auto-termination —
  the product's central money guard, switched off by a safety feature. Two of the
  three proposals claimed the opposite until this was pointed out.
- A supervisor that quietly revives a crashing backend converts a loud failure
  into a quiet one, which is the direction this entire codebase spends its effort
  travelling away from.

So the strongest thing this module does is print a sentence. A test greps its own
source for `Popen`, `os.kill`, `SIGTERM` and friends, so a later contributor who
adds the ability to act has to argue with the reasoning rather than with nobody.

**Wedged is not dead, and the thresholds are measured.** The same log carries
nine `event_loop_blocked` warnings, worst 4.4s. A process that is alive and slow
must never be handled like one that is gone, because the correct responses are
opposite. So `lagging` starts at 2s — just above the worst observed stall — and
`wedged` at 10s, far enough beyond the distribution that the verdict means a real
wedge. Both are reported; neither is acted on. Guessing those numbers instead of
reading them off the record would have been the same species of error as the rest
of this file.

**`unknown` is a real answer.** Where `pgrep` does not exist (Windows, a stripped
container) `shell_running()` returns None, not False — answering False would
manufacture a `backend_died` verdict out of a question that was never asked. Same
rule as `busy: null` in the instances payload, and `previous_run_ended_cleanly`
returning None on a database with no history rather than reporting a crash.

**No invented numbers.** The message says *"3 instance(s) still running on Lambda
and still billing"* and never a dollar figure, because `live_launches()` selects
no rate column. On its first real run against the live database it reported three
while a stale `list_instances` in the same session said one — and the reporter
was right: two more A100s had launched four minutes earlier. The tool caught its
author being out of date, which is the job.

**What it does not cover.** It cannot see a backend that is up and wrong, only
one that is absent or unresponsive. `manifold-watch` runs for as long as someone
runs it; it is not a daemon and does not survive a logout — making it one is a
launchd/Task Scheduler decision the owner should make deliberately, not something
to inherit from a bug fix. And the tombstone only starts telling the truth after
the first relaunch that carries it; until then `previous_run_ended_cleanly`
reports None, which is honest rather than wrong.

## 2026-08-17 — The fleet panel, and why it does not stream

**Decided:** `MultiGpuTelemetry` is replaced by `FleetPanel` — one compact row per
running instance (name, purpose, GPU and VRAM bars, activity state, idle
countdown) with an aggregate footer. It reads the LAST RECORDED telemetry sample
from SQLite, served as a new `telemetry` key on each row of `GET /instances`, and
it opens no stream of its own.

**What it replaced.** The old panel called itself "Real-time multi-node cluster
aggregation" and aggregated nothing: it was a tab switcher that rendered ONE
instance at a time using the same `TelemetryChart` the instance card already shows
below. So it duplicated the card, labelled each box by launch id while the card
labelled it by name — two names for one box on one screen — and it did not use
Manifold's actual cluster concept at all, listing active launches instead.

**Why it looked broken, which was a third, separate thing.** It sits in a
half-width cell (`grid-cols-1 lg:grid-cols-2`), and CSS grid rows stretch to the
tallest sibling. One small tile inherited `VisualTaskGraph`'s height, leaving a
column of dead space. Fixed with `items-start` on the row and `self-start` on the
panel. The same squeeze is why the card's text wrapped mid-word: `TelemetryChart`
is built for a full-width instance card.

**Why SQLite and not the live stream.** This is the load-bearing decision.
`TelemetryChart` gets its numbers over a WebSocket that the backend feeds by
opening and tearing down an SSH local port forward **every two seconds**
(`sidecar_client.py`, `_request` → `_forward` → `finally: close`). That is
affordable for one focused chart. For a fleet list it is not: eight rows would be
roughly 240 SSH channels a minute to draw eight progress bars, duplicating work
the dispatcher already does on its own 30s telemetry loop. Nothing in that chain
multiplexes — `sidecar_for()` builds a fresh client per call.

So the panel reads `telemetry_samples`, which is already collected and paid for,
via one hoisted `db.latest_telemetry()` query for the whole fleet. Not one query
per instance inside the loop: this route is the hottest in the app (the home page
polls it every 2s) and an N+1 there is the shape of the pile-up Phase 93 had to
undo. The panel itself polls nothing — instances are passed down from the page,
which is already polling.

**The cost of reading a stored sample is that it can be stale, so the panel says
so.** Each row carries `at`; past 150s the bars grey out and the row is labelled
with the reading's age. The aggregate averages only over boxes with a current
reading and reports how many were excluded, because folding a stale or missing
box in as zero would drag a busy fleet toward idle — the same
absence-treated-as-a-zero mistake the rest of this file keeps unlearning. An
instance never sampled is absent from `latest_telemetry` entirely and renders as
"No GPU reading yet — not the same as idle", never as 0%.

**Two defects this surfaced, both mine, both from the release two hours earlier.**

- `Instance` in `lib/api.ts` did not declare `activity`, `created_by` or
  `purpose`. The backend had been sending them since v0.2.4 and TypeScript did
  not know they existed; there were zero consumers. Fields shipped for agents,
  invisible to the app.
- `idle.busy_util_pct` was documented in config.yaml and **unreadable**.
  `load_settings` names every idle field explicitly, so a setting missing from
  that list keeps its dataclass default whatever the file says — which made "set
  it to 0 to switch the check off", a sentence I wrote in that file, untrue.
  Also fixed: `_iso_seconds_ago` emitted microseconds while `db.utcnow()` writes
  `timespec="seconds"`, and SQLite compares these as strings, so a bound in the
  same second sorted after the stored value ('.' > '+') and silently dropped the
  boundary second from the window.

Both were found by standing the thing up against a mock backend and looking at
it, not by the tests — which is the same way the `busy: false` defect was found
two hours earlier, and is becoming the pattern worth naming: these tests are good
at proving the path they model and blind to the one the user takes.

## 2026-08-17 — The pages stop asserting what they do not know

**Decided:** Five fixes from an adversarially-verified audit of Jobs, Storage and
Autopilot, chosen because each one removed a FALSE CLAIM rather than adding
polish. Items that merely added information (instance names on job cards, unshown
backend fields, the server-template detection) were deliberately held.

**1. Outage honesty.** Jobs and Autopilot destructured only `data` from
`usePolling`, discarding `error`/`stale` — so `(tasks ?? [])` rendered "No active
jobs." and "No runs yet." out of a request that never returned, and Autopilot
showed the full "No brain available" setup tutorial for a backend that was simply
down. During the exact freeze this codebase spent Phase 93 fixing, the three
pages the owner would check all said *nothing is happening* while instances
billed. A shared `PollErrorBanner` now renders the same treatment the home page
already had (banner + snapshot timestamp + greyed, non-interactive content), and
every empty state is gated on `data != null`: "No active jobs." is only ever a
loaded fact, never a default. Storage had the INVERSE bug — `readOk` starts false
and only flips inside an effect that early-returns when nothing is selected, so a
healthy account with zero filesystems claimed "the backend or storage is
unreachable" forever, and every page load flashed it. A `fsLoaded` tri-state
splits loading / unreachable / genuinely-empty / no-match into four sentences,
because only one of them is bad news.

**2. Ceremony proportional to damage.** "Clear history" fired with no
confirmation and permanently deletes `task_logs` plus the succeeded-task rows
that `db.task_durations()` reads — one click silently flipped the EstimateWidget
on the same screen from "measured · N runs" to "rough · no history yet". The
per-file Storage delete confirm was the single word "Delete?" for a
possibly-16 GB checkpoint, while the whole-filesystem delete above it demands the
name typed back. Both now name what is destroyed; neither is a ritual.

**3. The last three raw `setInterval` loops.** The log tail (400 lines / 1.5s),
the readiness probe (5s), and the autopilot step poll (1.5s, the whole
untruncated step history each tick) — none with an in-flight guard or hidden-tab
check, the exact class Phase 93 eliminated everywhere else. Each is now a child
component that mounts only while relevant (logs open, run expanded, serve job
running), so `usePolling`'s mount-time tick doubles as the immediate first fetch.
That dodges both traps the naive conversions hit: wrapping the loader in a
conditional wipes loaded lines every tick, and swapping the hook in place shows
"No steps yet." for a full interval on expand.

**4. Outcomes the product reported that did not happen.** `dispatcher.py` writes
`error="cancelled by user"` precisely so a stop would not read as "a baffling
container exited 137" — and `task_queue.mark_finished` then maps any non-empty
error to `status="failed"`, keeping the container's real exit code. The author's
stated intent, defeated one function later; the frontend now honours it (zinc
`cancelled` badge, calm text, no exit code, no auto-opened post-mortem — the code
stays in Logs). Autopilot rendered every closing summary in the success tint,
including refusals ("No GPU launched; no spend incurred. Reason: …") — green now
requires `succeeded` AND `effect !== "no_effect"`. And a failed log fetch left
"(no output yet)" on screen, a confident claim the job produced nothing; unknown
now reads as unknown. Fixing the messages also un-hardcoded the ":8000" in
"Backend unreachable. Is it running on :8000?" — which this session watched name
the wrong port while the real backend listened on :8099, in the middle of the
new banner built to be trusted during outages.

**5. Text that existed to be read and could not be.** The rendered-config
preview — the thing you check before spending money — was 171px wide (~23
monospace characters, `white-space: pre`, no scroll): the Jobs page's 460px left
track, split again by the form's own `lg:grid-cols-2`. One deleted class; the
preview now gets the full 418px. Long S3 keys pushed Storage's delete-confirm
buttons off a viewport with `overflow-hidden` — a confirm that could not be
cancelled. Job-card headers packed ~718px into 586 with no wrap.

**Verified in a real browser, both directions:** with the mock backend up, the
seeded job renders; killed mid-view, the banner + greyed snapshot appear and "No
active jobs." does not; cold-loaded during the outage — the manufactured-claims
case — Jobs, Autopilot and Storage all decline to invent an empty state. 15
assertions, all of which fail against the previous code.

## 2026-08-17 — Observed: a backend restart does not touch in-flight instance work

**Recorded as an observed property, not a design intention** — the design intent
existed (instances outlive the backend; `resume_pending_launches()` and
`adopt_running_instances()` re-attach on boot), but tonight it was demonstrated
under both lifecycle phases, on the live account, by accident of timing rather
than by test:

- **Mid-boot** (v0.2.4 install): an A100 was 181 seconds into boot when the
  backend went down for 331s. The launch row persisted, the boot continued on
  Lambda's side, and the new backend resumed the wait and adopted the box.
- **Mid-transfer** (v0.2.6 install): a detached rsync — 34 GB, 11,690 files,
  running between two instances — started ~7 minutes before the restart and ran
  straight through the 24-second window. It never blinked, and a full `-c`
  checksum verification afterward reported zero mismatches across every file.

What actually breaks during a restart is exactly one thing: MCP/HTTP calls fail
for the duration, including parked `wait_for_launch` long-polls, which return an
error the caller should retry rather than read as a failed launch.

**Why this is worth a line:** it is the safety argument for making the bridge
retry connection-refused errors through a restart window (a planned change), and
it is the fact that makes "install the new backend" a routine operation rather
than a scheduled outage. The etiquette of asking active sessions for a go/no-go
remains good manners; this entry is why it is manners rather than necessity.

## 2026-08-17 — Phase 95: facts move out of agents' memories

**Source:** a product review by the heaviest agent user this platform has had —
six launches, two mistaken terminations, a filesystem migration, a live backend
upgrade mid-run. Seven findings; five built, each chosen because it moves a fact
an agent had to REMEMBER into something the platform KNOWS. Verification
sharpened the best one: the "45s cap" they resented on run_command is ours
(capped so responses beat the MCP client's ~60s kill), and the nohup-and-poll
boilerplate they called their most repeated friction was prescribed by that
tool's own docstring. The workaround was our documented advice.

**run_detached.** The command travels to the box as SFTP bytes — never through a
shell line, so quoting stops being a hazard and injection stops being a
category — and runs under setsid with a wrapper that records the exit code.
State lives on the box plus one registry row, so a backend restart changes
nothing (the property observed twice on this account). The liveness half is the
point: the telemetry loop probes open handles in one round trip, and a live pid
is EVIDENCE that keeps the idle sweep away — fresh evidence only, two sampling
intervals, because stale confirmation protecting forever would be keep-alive
wearing a lab coat. Four states read literally: running, exited, vanished
(ended, HOW unknowable — exit_code stays NULL), unreachable (a state of the
connection, never of the command). The explicit touch-file hint for work started
OUTSIDE Manifold was considered and deliberately not built: run_detached exists
precisely so that work is started through Manifold, and two protection channels
would give the sweep two stories to reconcile.

**The truthful-or-absent rule is now a hard rule in CLAUDE.md**, not a pattern
in commit messages. And `purpose` is required at the agent surface: the MCP tool
refuses a purposeless launch with the reason, while the backend stays permissive
for the dashboard and older bridges. The dashboard's own launch form gained the
field it never had — the audit that added `purpose` to the API left the app's
own button producing unattributed boxes.

**Connection-refused retries, timeouts never.** A refused request never reached
the backend, so replaying it cannot double an effect; a sub-minute upgrade now
reads as one slow call. Bounded at ~40s because the MCP client kills the request
at ~60s and an answer nobody is listening for is not an answer. A TIMED-OUT
request may have landed — replaying one could launch a second GPU — so timeouts
surface immediately, always.

**A drifted bridge says so.** /health now carries the backend version; the
bridge (stdlib-only, per the AST wall — it reads its own version from
importlib.metadata precisely because it may not import app modules) compares
once and appends one line to every result while behind. Twice a tool shipped
that a running agent provably needed and could not call, with nothing telling it
a newer surface existed. The bridge still cannot be refreshed mid-session — it
is a child of the agent's session, not of the app — but "you are behind, and
here is what that costs you" is the half Manifold can own.

**Storage is an estimate, and says whose.** Lambda publishes no filesystem rate,
so ~$50/month sat invisible in every reportable number until a manual audit.
The rate now lives in config.yaml where the user vouches for it; spend reports a
`storage_estimate` block computed FROM its own displayed figures (the two shown
numbers multiply to the shown estimate), never folded into launch totals, and
absent — not $0 — when the rate is 0 or the filesystems cannot be read. Born
readable: a test loads it from YAML, the busy_util_pct lesson applied at birth.

**Deferred:** multi-filesystem mounts (the provider layer already takes a list;
Manifold's request models narrow it to one — a launch-path change deserving its
own phase), and true mid-session bridge refresh (not Manifold's to fix).

## 2026-08-17 — Design constraint recorded for the vllm extra_args passthrough

Not built yet (queued for the next phase); written down now because it is the
kind of fact that dies in a chat scrollback. Both agent reviews rank a template
`extra_args` passthrough for vllm-serve as the highest-leverage missing piece —
one inexpressible flag (`--max-num-seqs`) forced a hand-rolled server that cost
proxy routing, activity visibility, log streaming, and restart supervision in
one move. The refinement, from the session that hit it: **the allowlist matters
more than the passthrough.** `--max-num-seqs` and `--gpu-memory-utilization`
are tuning knobs; `--download-dir` and `--trust-remote-code` are supply-chain
surface. A template that passes arguments through verbatim has traded an OOM
problem for a supply-chain one. A dozen NAMED flags covers every case either
reviewer hit; anything outside the list is refused with the list in the error.

## 2026-08-17 — Phase 96: the missing flag, and three cheap truths

**The flag.** Both agent reviews ranked the same root cause first: vllm-serve
could not express `--max-num-seqs`, so a model that OOMs a 40 GB A100 without it
forced a hand-rolled server — which then cost proxy routing, activity
visibility (the 07:42 reap), log streaming, and restart supervision, all
casualties of one inexpressible flag. The fix is `extra_args` on vllm-serve,
built to the constraint recorded before it: **the allowlist matters more than
the passthrough.** Twelve named tuning flags; `--trust-remote-code` and
`--download-dir` are deliberately absent (supply-chain surface, not knobs); the
backend refuses anything else at enqueue with the full list in the error, and
`to_api` publishes the list so the wall is discoverable without being hit.
Mechanically safe by construction: the template's bootstrap builds argv in
Python and execvp's it — no shell ever sees the value — so validation is purely
about which vLLM flags pass, with a conservative value charset anyway. The
mechanism (`arg_allowlist` on any string parameter, load-time-checked) is
generic; sglang-serve can adopt it when someone needs it.

**Three truths.** The launcher can now set the display `name` from MCP (a box
got hand-renamed in the UI mid-incident because a name was the only ownership
signal that existed; `LaunchRequest` had the field all along — the tool never
exposed it). Spend breaks down by `purpose` (and the Phase-81 `created_by`
grouping is finally surfaced to agents via `get_spend_breakdown` — it existed
for months with no agent-reachable reader, the unshown-field pattern again).
And the rescue hook's scope is stated where it matters: `/workspace/ephemeral`,
NOT `$HOME` — so "files_found: 0" reads as "nothing in scope", not "nothing was
lost", on the two tools whose descriptions imply safety.

**A caveat learned live:** Lambda's `bytes_used` counter lags real contents by
hours — a filesystem that had just served a 16 GB model read 0 bytes. The
storage estimate's note now says so; a single reading is not evidence either
way, in either direction.

## 2026-08-17 — Phase 97: a ceiling anchored where the work starts

**Decided:** `max_active_seconds`, a second per-launch ceiling anchored at
`active_at` (health-check pass) instead of launch acceptance. The absolute
`max_lifetime_seconds` remains the outer bound; either firing terminates
through the same rescue-files-first flow, and the audit detail names WHICH
ceiling fired.

**Why:** the folklore. An agent measured 35 minutes of a 3-hour ceiling spent
before the first token — boot, a driver reboot, a ten-minute model load — and
began sizing every ceiling as "run + 40 minutes" by hand. Sizing rules that
users must carry in their heads are exactly what a platform exists to absorb;
the anchor (`active_at`) had been recorded on every launch row all along.

**The rules it inherits and the one it does not.** Deferral is identical to the
absolute ceiling (a batch job pins; unreachable refuses — you cannot rescue
what you cannot reach). The floor is NOT: `validate_max_lifetime`'s floor adds
the whole boot budget because its clock starts before boot; the active clock
starts after, so its floor is just the minimum idle window (a shorter bound
would out-race the idle sweep itself). Still reject-not-clamp — silently
rewriting a number that destroys instances is its own kind of lie.

**Truthful-or-absent, applied:** a box that has not reached active has no
clock. Breach None, countdown None — never 0 — because "no clock yet" and "0
seconds left" are different facts on a destructive control. The card renders
"(clock starts when the instance is active)" for that state, and the warning
path warns on whichever ceiling lands sooner, named.

Launch-time only for now: the per-instance edit route still edits only the
absolute ceiling. Deliberate scope cut, noted here so it is a decision rather
than an oversight.

## 2026-08-17 — Phase 97, parts 2-3: lifetimes reach the log, and Settings uses its page

**Instance-lifetime worklog entries.** get_work_log answered "what happened on
this account" with jobs and autopilot runs only, so days of raw GPU sessions —
launches, notes, durations, costs, terminations — left no trace, and "what are
these A100s?" became a whodunit. Every launch that settles now writes one entry
from data already held: purpose (or "(none stated)"), launcher (or
"unattributed"), active and total time, a cost upper bound carrying spend.py's
own disclaimer, and the REASON it ended — threaded from the sweep, so an idle
reap logs "idle: idle 1811s (limit 1800s)" and the reconcile path logs
"terminated outside Manifold". Best-effort by construction: a log entry must
never be able to break a termination, and unknowable durations are omitted,
never zeroed. Fixing the reason plumbing surfaced five tests asserting
terminate()'s kwargs EXACTLY (`== {"force": False}`); they now assert the claim
they guard — force is False, never unattended — instead of an incidental dict
shape.

**The Settings page.** Every card lived in a 672px column with no mx-auto —
left-hugging inside the centered 1104px layout, dead space growing with the
window. Now: the Status card spans the full container; everything below flows
in two PACKED column stacks. Not grid auto-placement — the first attempt showed
placement pairing a short card with a tall one and leaving a hole beneath it
(screenshotted, rejected) — two space-y flows pack each column tightly, credentials
entry down the left, the big reference panels down the right, single column
again on narrow windows. Verified by screenshot against the mock rig, not by
assumption.

**Process note, earned twice tonight:** two concurrent `uv run` invocations
against the same project can deadlock on the environment lock — a 4-minute
suite sat wedged for 1h40m while the visual rig's mock backend held uv's
attention. Run the rig or the suite, not both.

## 2026-08-18 — Phase 98: the front door tells the truth, and the hot table stops growing

**The agent onboarding doc was four phases stale.** `docs/manifold-skill.md` is
the first thing every agent reads (`get_skill`, ordered by the MCP server's own
instructions), and it described the pre-incident surface: no `purpose` (now
required — the doc walked new agents into a schema error), no `run_detached`,
one ceiling, and an idle-protection claim that had become false. Every peer
session this week learned the new surface from chat messages — the exact
failure class both reviews named, at the documentation layer: data that existed
and was not carried to the sentence agents act on first. The doc now opens its
multi-agent section with the three rules the incident taught, each with its
one-line origin story, because a rule with its incident attached survives
paraphrase. `mcp-setup.md`'s tool table matches the real signatures.

**Telemetry retention.** `telemetry_samples` gained a row per connected
instance every 30s forever, and since Phase 96 it is read on every `/instances`
poll. An hourly prune now rides the telemetry loop (no loop of its own).
Default 30 days, DELIBERATELY equal to `max_lifetime_max_seconds`: idle-spend
accounting reads samples across a launch's whole window, so no live launch may
outlive its own telemetry. 0 keeps everything. One audit row per prune that
deleted anything.

**`audit_log` is never pruned, and that is now pinned by a test** that greps
the db module for `DELETE FROM audit_log`. It is the forensic record:
reconstructing one night of terminations depended on rows nobody knew they
would need. Whoever adds a prune path someday argues with that test and that
night, not with nobody.

## 2026-08-18 — Design constraint recorded: a sync helper must emit what it excludes

Not built (no sync/migration helper exists yet); written down for whoever builds
one. A storage migration deliberately excluded a 14 GB directory as
"rebuildable intermediates", then deleted the source — and the exclusion turned
out to hold the only surviving sources for 8 game characters. The tooling did
nothing wrong; the sync ran exactly as asked. The failure was that "probably
rebuildable" was a judgement made in the abstract, checkable by nobody until it
was too late. The migrating session's own repo rule now: the exclusion list is
committed BEFORE the source is deleted. If Manifold ever grows a sync or
migration helper, it emits the excluded-file manifest by default — making that
failure structurally hard to repeat, rather than dependent on someone
remembering to look at what they chose not to copy.

## 2026-08-17 — Phase 99: registered endpoints, the other half of "hand-started"

The heaviest agent user's #2: they hand-started a server over SSH (a flag the
template could not express at the time), and the fallback silently cost them
everything the product does — proxy routing said `no_model_served`, the idle
sweep saw nothing Manifold-visible using the box (the 07:42 reap terminated it
at 100% util), no restart supervision. `extra_args` (Phase 96) removed the most
common REASON to hand-start; `register_endpoint` makes the remaining cases
first-class instead of invisible. Both halves shipped, "invisible busy server"
stops being a construct that can exist.

**One integration seam.** `_serving_endpoints()` in main.py already feeds
`/v1/models`, model resolution, completions, and readiness. Registered rows
merge there with a synthetic task id (`ep:{instance}:{port}`) — the readiness
cache keys on the task-id string, so registered endpoints get the same
model-loading probe as job-started ones with zero new code paths. Alternative
considered: a parallel routing table consulted by each proxy route. Rejected:
two lookup paths is how one of them goes stale.

**Activity for free, by design.** Proxy completions already call
`touch_activity`; anything routable is therefore idle-protected. The feature is
mostly the ROUTE, not a new activity source.

**A row is served only while the instance has a live managed connection.**
The row may exist while the box reboots, but offering an unreachable box in
`/v1/models` hands a client a route to a timeout dressed as a model.

**Registration dies with the instance.** Both settle sites (terminate and the
external-termination reconcile) drop the instance's rows right after the
worklog write. A route to a gone box that still looks like a served model is
exactly the stale-fact class this codebase exists to not have.

**Re-register upserts.** Restarting a server on the same port is the normal
case, not a conflict; PRIMARY KEY (instance_id, port) + ON CONFLICT UPDATE.

**Deregister touches nothing on the box** — it stops routing, it does not kill
the process. Killing something we did not start would be the mirror image of
the incident that built this product. A test pins that no SSH command runs.

## 2026-08-18 — Phase 100: the research-key vault

The owner's problem, verbatim in spirit: research API keys (YouTube, X, the
congress.gov keys behind Tally's pipeline) live scattered across every agent
CLI's own dotfolder. Every new agent means re-plumbing every key; every
rotation means hunting the copies. Manifold is the one thing every agent
already connects to, so the consolidated vault lives behind it.

**Handout model, not broker.** The backend hands the value to the caller
(audited, purpose required) rather than proxying the research API calls
itself. A broker never exposes values to agent context, but it needs
per-service request shapes for arbitrary APIs — not buildable in general.
The handout is exactly what agents do today when they read a dotfile, minus
the sprawl and plus a paper trail. Broker-only flagging per key is left as a
future tier.

**Two files, two blast radii — the load-bearing choice.** Values live in
`research-keys.env` in the data dir (0600, hand-editable), deliberately NOT
in `.env`. The handout endpoint reads exactly one file, so Manifold's own
credentials are STRUCTURALLY unreachable through it: get_research_key
("lambda_api_key") is a 404, not a disclosure, no matter who asks. Pinned by
test.

**Never in SQLite, never in an audit row.** The DB holds annotation only
(note, provenance, last-used). Audit rows carry name + purpose + length.
The MCP tools redact the value from their own audit args, AND /audit/agent
scrubs the value field of research-key tools server-side (exact tool+field
match — heuristic secret-sniffing would silently rewrite honest history, so
a benign "value" arg on any other tool stays verbatim). Both pinned by test:
the audit log is forever, so a secret must never enter it once.

**Purpose required at the BACKEND**, unlike launch purpose (MCP-layer-only).
Launch stayed backend-permissive for old bridges and the dashboard; this
endpoint is born with the requirement and has no legacy callers to indulge.

**Rejection over repair on values.** Leading/trailing whitespace and control
characters are refused with the reason, never stripped: silently mutating a
secret produces downstream auth failures that blame the wrong party.

**No MCP delete tool; no dashboard reveal.** Agents rotate by overwriting;
deletion is a human housekeeping action (Settings or the route). The
dashboard shows presence/length/annotation only — a value round-trip through
the browser puts secrets in DOM/devtools for no gain; the human's copy is
the vault file itself.

**The union view tells on discrepancies.** The list is file ∪ metadata: a
hand-added key appears with "provenance unknown", a hand-deleted value shows
present=false with its annotation intact. Neither is smoothed over — same
truthful-or-absent rule, applied to the vault's own bookkeeping.

## 2026-08-18 — Phase 101: the backend notices without anyone looking, and the telemetry stretches

**Reconcile rides the adoption tick.** Found the hard way on 2026-08-17
night: `instances_with_state()` is the external-termination reconcile point
(closes rows, reaps supervisors, stamps last-seen), but it ran ONLY when an
authed client polled `/instances`. No dashboard open + no agent polling =
a box terminated out-of-band kept its launch row open and its supervisor
reconnect-looping indefinitely. The dispatcher's adoption loop already did
one provider list per tick for the ADOPT half of the same sweep; the tick
now runs reconcile-then-adopt (`_adopt_tick`). No new poller (the phase-93
pile-up lesson), and the client's list cache makes the paired calls one
network request. Reconcile before adopt, deliberately: forget a recycled
IP before anything dials it.

**Telemetry grid: auto-fit, not a fixed column count.** The per-GPU grid
hardcoded `xl:grid-cols-2`, so a single-GPU box at full width rendered one
tile with a permanently dead right half (owner report, with screenshots).
`repeat(auto-fit, minmax(min(400px,100%), 1fr))` collapses empty tracks:
one GPU spans the full card, multi-GPU boxes tile 2-4 per row by available
width, narrow windows stack. Considered filling the right side with other
content instead; rejected - any fixed sibling recreates the same hole one
level up the moment a box has 2+ GPUs, and the sparklines are the part
that genuinely benefits from width. Same bug class as the Settings page
(fixed grid + auto-placement), same philosophy as its fix.

## 2026-08-18 — GCP persistence: designed, professor-cleared, deliberately not built

The owner asked whether GCP launches can have persistent storage. Answer
today: no (scratch-only, enforced at BOTH orchestrator.py ~513-518 and
gcp_provider.py ~358-361). The path forward was designed and passed
adversarial review, and implementation is DEFERRED until GCP ADC is
re-authed and GCP is in real use - building provider code nobody can
exercise is how drift ships.

The cleared shape, so the future implementer does not re-derive it:
Persistent Disk data volumes as a SEPARATE `volumes` concept (never a
"filesystem kind": list_filesystems carries bytes_used and backs the
S3-adapter Storage page, neither of which PD can honor, and a PD attaches
to ONE instance at a time - a docstring that says so fails a two-instance
plan at plan time instead of after the first box is billing). Mounted at
/lambda/nfs/<name> so the mount jail, {persistent} substitution, sidecar
browsing, and ephemeral-only rescue work unchanged. Format happens
POST-BOOT over the managed SSH connection, never cloud-init (cloud-init
cannot refuse-and-report; a failed mount leaves jobs writing to an
auto-delete boot disk believing it persistent). SQLite carries
formatted_at: NULL on a Manifold-created volume permits exactly one
format; formatted_at set with a blank blkid is a loud refusal, because
blkid-empty is the AMBIGUOUS case (never-formatted vs interrupted mkfs),
not the safe one. One-attachment enforced in the orchestrator naming the
holder; volumes are ZONAL and pin future launches to their zone (GPU
capacity is spotty per zone - the docs must say your data can be stuck in
a GPU-less zone; snapshot-restore is the named non-goal escape hatch).

Before building, re-verify the three seams above plus the /filesystems
payload shape - if any moved, re-derive; do not patch the design to fit.
The full amended design doc from the review session is not committed
(scratchpads die); this entry is the durable record.

## 2026-08-18 — One account-wide default provider, resolved in the orchestrator

**Decided:** `preferences.providers.default_provider` (config.yaml ships
`lambda`, the Settings page overrides it in SQLite) decides which cloud a
launch lands on when the caller does not name one. `LaunchRequest.provider`
and `request_launch(provider=...)` became `str | None`, where None means
"the account default", and `Orchestrator.resolve_provider` is the single
place that answers it. The launch row stores the RESOLVED name, never null.
MCP `launch_gpu` gained `provider: str = ""` ("" = follow the default), and
GET /launch-options follows the same default, accepts `?provider=`, and
names the cloud on every target row. There is deliberately NO MCP tool to
change the default.

**Alternatives:** (a) resolve in each client (the bridge, the dashboard) -
two places to answer one question, guaranteed to drift; (b) use the
registry's existing `set_active_provider` as process state - lost on
restart, invisible in the database, and untestable through the API;
(c) let agents flip the default over MCP - an agent quietly redirecting
where the money goes is not a setting, it is a footgun.

**Why:** When Lambda credits run low the owner wants to say "this project
runs on GCP" once and have every agent follow without any of them knowing
anything changed. Reading the preference at launch time (not at startup)
is what makes one flip reach agents already running. Three refusal paths
had to be made honest for this to be safe: an unconfigured provider lists
an EMPTY catalog, so a resolved-to-GCP launch would have died on "Unknown
instance type ... Valid types: " - now `CloudProvider.unconfigured_reason()`
answers with the gcloud command instead; a provider that cannot be read
raises rather than returning [], so the launch path translates
ProviderUnavailable/ProviderError into 503/502 LaunchRejected (same split
as GET /gcp/quota) with the provider's own fix sentence intact; and an
unknown provider name is refused at PUT /preferences (422 naming the
registered ones) and again at launch time, since a provider can be
de-registered after the choice was stored.

**What the toggle may NOT move,** each pinned in
tests/test_provider_toggle.py: an auto-managed job (queued against a Lambda
gpu_type, region and filesystem), a capacity watch (it polls the Lambda
catalog and fired on Lambda capacity), an autopilot launch (the brain chose
from the Lambda ladder), and clusters (nodes have to reach each other, and
only the Lambda path is proven multi-node). All four name their provider
explicitly. Clusters therefore stay explicit-lambda until cross-provider
clusters are designed; note there is a duplicate nested ClusterLaunchRequest
inside create_app that must be kept in step with the module-level one.

## 2026-08-18 — The concurrency/budget guard counts live instances per cloud, pending rows account-wide

**Decided:** In `Orchestrator._guard_capacity`, the live half of the
baseline comes from the LAUNCHING provider alone, while the pending half
(`db.pending_launch_count()` / `pending_launch_spend_cents()`) is
account-wide across every provider. So a running Lambda box does not hold
the single concurrency slot against a GCP launch, but a Lambda launch
admitted seconds ago does.

**Alternatives:** (a) sum live instances across every registered provider -
one unreadable or unconfigured cloud then vetoes launches on a working one,
and the "could not read it" case would have to be turned into a number;
(b) filter pending rows by provider too - symmetrical, but it drops the
protection that pending rows exist for (sibling launches admitted in the
same window all seeing the same baseline) for no gain, since a pending row
is Manifold's own commitment to spend regardless of where it was made.

**Why:** Both halves count something real and neither invents a number for
a cloud it could not read, which is the rule that matters here. Under the
default limit of one instance the asymmetry errs toward admitting a launch
on a second cloud, which is the direction a human can see and undo (the
box appears on the dashboard and bills visibly) rather than the direction
that silently refuses work. This became reachable in practice with the
Phase 102 default-provider toggle, so it is pinned by two tests as
intended behaviour rather than left to be rediscovered as a bug.

## 2026-08-18 — Phase 103: extra filesystems attach, but only the primary means anything

**What:** A launch may name `extra_filesystems` (up to 4) alongside
`filesystem`. All of them are passed to the provider, which mounts each at
/lambda/nfs/<name>. The primary keeps every existing meaning: {persistent}
in a template resolves to it, sync_outputs rsyncs to it, and a relative
path in the file routes resolves under it. Extras are reachable only by
absolute path, from run_command, detached commands, browse_files/
upload_file, and a shell.

**Alternatives considered:** (a) Change `filesystem` to a list. Rejected:
it breaks every existing client, template auto-launch and test for no
gain, and it leaves "which one is primary" undefined at exactly the
moments that matter (dispatch, sync, rescue). (b) Widen the template mount
jail to accept literal /lambda/nfs/* host paths so templates could mount
any attached filesystem. Rejected as a data-integrity hazard:
_validate_mount runs at template LOAD time and is instance-agnostic, so a
template hardcoding a filesystem name would pass validation and then, on
a box where that filesystem is not attached, make `docker run -v`
silently create an empty directory. The job would "succeed" against
nothing and write its output into a path that dies with the instance. The
sanctioned future path is a dispatch-time {fs:name} token resolved
against what the target instance actually has mounted, refusing the job
when it does not; that is deliberately not built here.

**Why the guards sit where they do:** Every rule (extras require a
primary; cap of 4; no duplicates including against the primary; no blank
names; each name exists and lives in the launch region; GCP is
scratch-only including the attach list) is enforced in
orchestrator.request_launch, not in the request model and not in a
client. Half the callers of that function are background loops that never
saw an HTTP request, and a rule in the pydantic model would not bind
them. The cap is Manifold's, not Lambda's - Lambda does not publish its
attach limit - so the refusal names the number instead of letting the
launch fail minutes later at the API.

**Storage:** a nullable launches.extra_filesystems TEXT column (JSON),
added through _ensure_column. NULL reads as the key being ABSENT from the
payload, never []. A pre-103 row and a single-filesystem row written
today are indistinguishable at the column, so [] would assert "we checked
this box and it has no extra mounts" - true for one, a guess for the
other. Absent is the honest answer for both.

## 2026-08-18 — Phase 104: the launch hands its own box the setup script

**No hook at the active transition; a reconciling sweep instead.** The
obvious design - fire the bootstrap when the launch flips to active - was
designed and then rejected. Three separate sites make a launch active
(the normal pipeline's _establish_connection, the resume-after-downtime
path, and orphan repair), so a hook is either written three times or
misses two cases. Worse, at every one of those points the SSH supervisor
is still CONNECTING and conn.run/conn.sftp_write raise, so the hook would
have to sleep-and-retry inside the launch path, where a crash loses the
start with nothing recording that it was owed. So nothing fires at the
transition. Dispatcher._sweep_bootstrap rides the telemetry tick beside
the existing detached probe and asks four questions: active launch,
script on the row, connection CONNECTED, and no detached row carrying
bootstrap:<launch id>. Waiting for CONNECTED happens by itself, all three
activation paths are covered by one piece of code, and adopted boxes (no
launch row) and auto-manage launches (no script) no-op.

**The detached row IS the exactly-once marker.** Not an in-memory flag,
which a restart forgets, and not a column on the launch row, which would
be a second thing to keep in sync with the work it describes. The check
deliberately ignores exited_at: a finished bootstrap must stop the sweep
as firmly as a running one, or every bootstrap would restart every tick
after it completed, and a setup script is rarely safe to run twice.

**The start sequence is shared, and its crash window is inherited, not
introduced.** SFTP the script, setsid it, read the pid, insert the row -
extracted out of the run-detached route into detached.start_detached and
called by both. Between the setsid line landing and create_detached
committing, a backend death leaves a live process with no row: nothing
probes or settles it, and a later retry starts a second copy. That window
is as old as Phase 95 and the extraction neither widens nor closes it;
naming it here is the point, so nobody rediscovers it as a bootstrap bug.

**A failed bootstrap does not touch the box.** Nonzero exit does not
terminate and does not clear keep-alive. A typo in an apt line must not
destroy work already on that disk - the guard-that-destroys-on-a-typo is
the incident this codebase has already had. It reports instead: the
bootstrap field on the instance, and one notification.

**One ping, from whichever settle site wins.** Two independent places
settle a detached row (_probe_detached and the status-poll route), and
which one sees an exit first depends on whether anybody happened to be
polling. Both call bootstrap.announce_exit; notify_once keyed on the
handle makes the loser a no-op. Pinned by two tests, one per order. A
vanished bootstrap (no exit code) deliberately does NOT ping: a Lambda
driver-upgrade reboot looks exactly like that and is not a failure.

**Audit gets size and a short sha256, never the script.** The run-detached
route logs (note or command)[:160], which for a bootstrap would put an
`export HF_TOKEN=...` into a table every viewer reads, so the bootstrap
has its own action (bootstrap_started) and its own detail line. The MCP
bridge does the same split: args (the audit copy) is the body minus the
script, plus bootstrap_bytes. NOTE: the script IS still readable through
GET /launches (viewer role) and the viewer-readable detached routes,
which have always returned command verbatim - left as-is for consistency;
if launch payloads should redact it, the detached routes need the same
treatment in the same change.

**Bootstrap does not gate job dispatch.** A queued job can start while
the bootstrap is still installing; they do not wait for each other.
Collisions of the dpkg-lock class are the user's to sequence, exactly as
they were when the same commands were typed by hand after the box came
up. A hung bootstrap holding an implicit barrier would block work that
had nothing to do with it.

**Absent until there is something real to say.** The instance payload's
bootstrap field is absent both when no script was given and during the
window (up to one telemetry interval) before the sweep starts it. A fifth
"pending" state was considered and dropped: the four states are read
verbatim off the detached machinery, and "we have nothing yet" is exactly
what absence means everywhere else in this codebase.

## 2026-08-18 — Phase 105: the GCP form works for the auth path the docs teach

Found live, the first time a real project was configured: GCPConfigRequest
required `credentials_file` (min 8 chars), but the PRIMARY documented path
is ADC with no file at all - so Settings 422'd on exactly the setup it
exists for, and had the empty string saved instead, an empty
GOOGLE_APPLICATION_CREDENTIALS would have OVERRIDDEN working ADC (the SDK
treats the variable's presence as an instruction). Now: only project_id is
required; zone/credentials are written to .env only when non-empty; a
named credentials file must exist AT SAVE TIME (a typo'd path otherwise
surfaces as an inscrutable SDK error at next boot, long after anyone
remembers typing it) and the refusal teaches the ADC alternative.

Also closed the landmine that this fix's own tests stepped on: the test
suite's shared `client` fixture now isolates env_path (like db and
research-keys before it) - without that, settings-route tests write into
the developer's REAL repo .env, which is exactly what happened while
testing this fix (three junk lines, removed).

## 2026-08-18 — Phase 106: "connects cleanly to harness apps" becomes a checkable claim

Claude Desktop declared manifold dead: its second bridge spawn took 57s to
answer `initialize` and the client's deadline expired. Every existing
doctor check said all clear, because registration, backend health and
token status are all upstream of the failure the user actually hit. Three
findings, three fixes:

**The audit cleared our code and convicted the workload.** The bridge's
cold path has no blocking I/O (no socket, no DNS, no retry before
initialize - the tempting 40s ConnectError loop runs strictly after, per
tool call). What every spawn DID do: extract 87MB / 2,206 files / 76
dylibs to a FRESH temp dir (fresh paths = guaranteed macOS assessment
cache miss), then import the entire server graph (fastapi, asyncssh,
boto3) for a stdio bridge that uses none of it. desktop.py now imports
uvicorn/app.main inside the server branch only, pinned by an AST test on
module scope. Measured: bridge spawns dropped ~1.5s -> ~0.5s median in
the onedir prototype with this change.

**The doctor performs the real MCP handshake.** `--doctor` now spawns the
bridge exactly as a client would, speaks JSON-RPC over its stdio
(initialize, initialized, tools/list), and reports per-phase millisecond
timings and the tool count FROM THE REPLY - one solo probe plus two
concurrent (Claude Desktop runs a main copy and a shared-pool copy; the
concurrent case is the one that failed). The only honest answer to "does
Manifold connect cleanly to a harness app" is to BE the harness app.

**Bridges die with their clients now.** A client that SIGKILLs the
onefile bootloader cannot reach the python child (SIGKILL is
unforwardable), which survived holding dead pipes; the stdin-EOF watchdog
cannot run on the bridge (stdin IS the protocol). The bridge polls its
parent and exits on reparent-to-1. Swept from this machine today: 58
leaked extraction dirs, ~2.5GB.

**Recorded for the gate - onedir, measured and waiting on a go.** A/B
under load: onefile blew a 30s handshake deadline 3 times in 20 spawns
(tails 12.5s, 19s, 23s+); ONEDIR NEVER MISSED in 40+ (worst 7.1s, median
0.47s solo / 0.58s concurrent with the lazy imports). Extraction and its
per-spawn assessment disappear entirely; dmg grows ~0.5MB (zlib eats the
file-count difference). Integration verified in prototype: build script
--onedir, tauri resources dir, a 51KB C shim at the old
Contents/MacOS/manifold-backend path exec'ing the real binary so every
existing client registration stays valid. Only CI and a real install can
settle: the Windows msi layout, signing over the resource tree, and
whether the 57s stall is truly gone. TRAP recorded: `mcp` unpinned
resolves to 2.x and PyInstaller silently omits it (runtime
ModuleNotFoundError); uv's lock protects CI today.

Also fixed off-repo, on this machine: Codex and Gemini CLI had NO
manifold registration at all (added, with startup timeouts); Claude
Desktop's entry gained startupTimeout=120000, so even a worst-case
assessed spawn connects. The permanent fix beyond all of this is code
signing + notarization - signed binaries skip the assessment stalls -
which costs an Apple Developer account and is the owner's call.

## 2026-08-18 — Phase 107: favorite templates lead every list

The quick-jobs picker passed twenty entries and finding YOUR job became a
scan (owner report, with screenshot). Favorites are a TemplatePrefs
preference (SQLite via the existing PUT /preferences flow; config.yaml
ships none), and the ORDER is decided once, in the /templates route:
favorites first in the user's stored order, remainder unchanged (stable
sort). Every client inherits it - the dashboard select renders Favorites /
All templates optgroups, and MCP list_templates tells agents to prefer a
favorite: it is the one the user actually reaches for.

Two deliberate edges: a favorite naming a missing template is KEPT in the
preference but rendered nowhere (deleting a template must not silently
edit the user's preferences - restore the template and the pin is back),
and validation trims/dedupes/caps at 50 in preferences._validate, the
module's documented clamping contract, not a route rejection.

Off-repo, same session: the Gemini CLI is retired in favor of the AGY
(antigravity) CLI; manifold is now registered in BOTH of its twin
mcp_config.json files (they are byte-identical copies and the binary's
reader is unknown - editing one risks the other being the live one).

## 2026-08-18 — Provider expansion: surveyed, one candidate, deliberately not built

The owner asked whether Manifold should cover VM providers beyond Lambda
and GCP. A five-family survey (verified against primary docs, grades and
unverifieds recorded in docs/provider-survey-2026-08.md) says: the single
integration worth building is SHADEFORM, an aggregator whose one REST API
fronts ~20-30 clouds of real SSH-able VMs with startup scripts - it
satisfies the whole provider contract, claims zero markup in its own
docs, and SkyPilot already ships it as a target, which proves the
one-integration-many-clouds pattern under the same requirements. Direct
integrations that also graded well (Crusoe A, DigitalOcean A-,
TensorDock A-) become largely redundant behind it. RunPod, despite the
biggest indie mindshare, is a container platform whose pods cannot run
Docker - our template/sidecar spine breaks there - and the serverless
tier (Modal, Together, Replicate, Baseten) stays ruled out for the same
reason TPUs were.

NOT built now, on the drift rule: provider code nobody exercises is
where bugs live (the GCP config form proved it), and the owner currently
holds credits only for Lambda and GCP. The gate for building Shadeform:
the owner opens an account and puts ~$10 through it, and the phase lands
with a live cheap-SKU validation launch like GCP's. The survey also
surfaced the real strategic frame: SkyPilot's March 2026 Agent Skill
makes agent-launches-GPU table stakes; Manifold's moat is the guardrail
layer (unbypassable-by-construction guards, approval gates, audit,
save-before-destroy), so breadth should come cheap (the aggregator),
never as the product's main bet.

## 2026-08-18 — Phase 108: the cursor left the lock, and CI cried wolf twice

The same test failed two GREEN trees in one day on CI (once on a
docs-only commit), each time with a just-written task row reading back as
None or with NULL parameters. The mechanism: `Database._execute` locked
execute+commit but RETURNED THE LIVE CURSOR, which call sites consumed
outside the lock - and a cursor on a shared sqlite3 connection is reset
by the next statement from any thread. The app itself is single-threaded
asyncio; the exposure is tests driving the queue/db directly from the
pytest thread while the app loop queries concurrently, which only
collides on loaded runners - which is why it never reproduced locally.

Fix: _execute now MATERIALIZES rows inside the lock and returns a
cursor-shaped stand-in (fetchone/fetchall/rowcount), so all ~100 call
sites keep working unchanged. Every query in the codebase is small and
bounded, so full materialization costs nothing measurable. A hammer test
(300 cross-thread write-then-read cycles against a competing query loop)
pins the fix. A flaky red is worse than a red: two more of these and
nobody believes CI at all - that is why this jumped the queue.

## 2026-08-19 — The first real GCP launch: validated, with three real findings

The GCP provider path got its phase-gate validation: one n1-standard-4-t4
in us-central1-a ($0.54/hr, ~10 minutes, ~$0.10), launched and driven
entirely through the MCP bridge the way an agent would. Proven live:
launch_gpu(provider="gcp") creates a real VM with the resolved provider
stored on the row; the lifetime-vs-boot-budget guard rejects a too-small
ceiling with the right message; the managed SSH connection dials and
reconnects; cloud-init installs driver 595 + Docker + the nvidia runtime
(~7 min, DKMS dominates); the sidecar serves telemetry into
list_instances; run_command audits every call; a container sees the T4
(`--gpus all` works); the scratch-only mount-jail guard refuses gpu-smoke
with a clear error; and terminate leaves nothing behind at the provider
(verified against the GCE operations log with the backend's own ADC).

Three real findings, all one root cause - GCP's RUNNING is not Lambda's
active - scoped as phase-110:

1. PREMATURE ACTIVE. gcp_provider maps RUNNING -> "active", and
   _establish_connection stamps active_at without waiting for SSH, so
   wait_for_launch says "SSH is up" ~36s after acceptance while sshd is
   minutes away, and max_active_seconds starts burning during boot -
   the contract says boot never spends it. Fix: hold the active stamp
   until the ManagedConnection actually connects (provider-agnostic; on
   Lambda nothing changes because provider-active already means SSH-up).
2. BOOTSTRAP RACES CLOUD-INIT. _sweep_bootstrap fires on the first
   CONNECTED tick; on GCP that is minutes before cloud-init finishes, so
   the launch bootstrap ran against a box with no /workspace/ephemeral,
   exited 1, and the exactly-once marker (correctly) never retries. The
   init script already ends with `touch /var/run/manifold-init-done` -
   the sweep should gate on that sentinel.
3. DOCKER-GROUP RACE. The SSH connection authenticates before cloud-init
   adds ubuntu to the docker group, so every exec channel on that
   connection gets "permission denied" from plain docker (sudo works).
   Lambda images ship the membership, which is why it never bit. The
   active-gate fix (reconnect after init-done) resolves this too.

Two things that LOOKED like bugs and are not, recorded so the next
reader does not re-investigate them: (a) terminate's rescue found 0 files
despite a planted validation-proof.txt because the sidecar's
unpersisted scan matches DEFAULT_VALUABLE_PATTERNS (weights, images,
datasets, media) and *.txt is deliberately not in the class - the hook
worked as designed; whether the pattern list should widen (*.json, *.md,
*.txt) is a policy question for the owner, not a defect. (b) the MCP
bridge reported "backend unreachable" on the terminate while the backend
was fine: a GCE instance delete legitimately takes ~68s (the provider
waits the operation out) and the bridge's HTTP timeout is 60s, so the
call succeeded and its rescue report was lost in flight - terminate
needs the same bounded-wait shape as wait_for_launch. The reconcile
sweep then labeled Manifold's own in-flight delete
"external_termination_detected"; an in-flight terminate should suppress
that conclusion for its instance.

## 2026-08-19 — Phase 109: the backend loads in place (onedir), and the old path still answers

The frozen backend moves from PyInstaller --onefile to --onedir. The
onefile binary re-extracted 87MB (2,206 files, 76 dylibs) into a fresh
temp dir on EVERY spawn, and macOS re-assesses every fresh extraction:
under load that put 12-30s tails on the MCP handshake (3 misses of a 30s
deadline in 20 spawns) and leaked a _MEI dir per non-graceful exit
(~2.5GB found and swept on 2026-08-18). Onedir loads in place: no
extraction, no per-spawn assessment, nothing to leak. The lazy-import
work (phase 106) had already matched onedir's MEDIAN on onefile - this
phase is for the TAIL and the leak, and the honest framing is
reliability hardening, not speed.

The path every MCP client is registered against
(Contents/MacOS/manifold-backend) cannot move, and Tauri resources land
in Contents/Resources - so on macOS a 34KB C shim
(scripts/backend-shim.c) stands at the old path and exec()s the real
binary in Resources/backend/. exec, not spawn: the client's pid IS the
backend, stdio passes through, kills land on the real process, and the
parent-death watch is untouched. argv[0] is rewritten so
sys.executable-relative logic (doctor --handshake respawns itself)
resolves inside the bundle. On Windows no shim: externalBin and
resources both land in the install root, so the real exe and _internal/
sit adjacent by construction. One staging script
(scripts/stage-sidecar.sh) owns both layouts;
desktop/scripts/prepare-sidecar.sh (a drifting duplicate of the old
workflow step) is deleted.

Measured on the assembled bundle layout (this machine, arm64): 30
spawns, initialize 275-377ms, worst 377ms, zero outliers - vs the
installed onefile's 473ms median with the documented tails. The server
path boots and serves the dashboard through the shim (mock, :8123). The
desktop workflow now proves the built bundle on every macOS build: it
spawns the .app's own sidecar path and requires the JSON-RPC handshake
to answer (--doctor --handshake needs no running backend - verified
against a dead port). What only a real install can settle, as with every
desktop change: the msi layout on real Windows, and dmg behavior under
Gatekeeper quarantine (CI-built apps are never quarantined).

## 2026-08-19 — Phase 110: "the provider says active" is not "the machine works"

The three findings from the first real GCP launch, fixed. On Lambda,
provider-active effectively means sshd is up and the image is already
provisioned, so the launch pipeline could treat the two as one fact. On a
stock-Ubuntu GCE box they are six minutes apart: RUNNING at ~36s, sshd at
~90s, cloud-init done (NVIDIA driver built, Docker, the NVIDIA runtime, the
sidecar) at ~7 minutes. Everything below follows from separating them.

**The launch row stays 'booting' through the new gate. No new status.** A
'provisioning' status was designed and rejected: resume_pending_launches
skips anything that is not 'booting', so a restart would strand every row in
it; launch_progress would fall through to its empty-detail fallback and lose
the boot countdown; the dashboard's booting card branches on the phase; and
the MCP status enumeration would go stale. Keeping 'booting' makes the ROW
the state, and restart survival comes free - which is the same reason the
gate is a reconciler rather than a hook.

**connected_at is a new column, and it is the anchor.** Persisted, not held
in memory, because cloud-init keeps working while the backend is restarting
- a --reload dev loop that handed every box a fresh window would never
notice one that is stuck. Deliberately different from _wait_until_active's
restart-forgiveness (a fresh timeout window per resume), which is right for
a window measuring OUR polling and wrong for one measuring the box's own
work. NULL means "we never observed SSH", never "SSH came up at time zero".

**The gate is a reconciler; the launch task drives the same function as a
fast path.** sweep_provisioning rides the telemetry tick beside
_sweep_bootstrap, for the same reason Phase 104 gave: three sites open a
connection (the pipeline, resume-after-downtime, adoption) and at none of
them is readiness knowable, so nothing fires at a transition. It is also
awaited in a bounded loop by _establish_connection and by the
resume-after-downtime path - not as a second implementation (there is one:
the sweep decides, the row records) but so a ready box is promoted in
milliseconds instead of up to one telemetry interval, and so wait_for_launch
still returns a settled launch. Lose that task to a crash and the sweep
picks the row up exactly where it was.

**A separate provisioning budget, and its expiry never destroys anything.**
boot_timeout_seconds is 2400s calibrated to the provider-boot worst case
alone; folding cloud-init's tail into it would make today's successful
40-minute Lambda boots start failing. launch.provisioning_timeout_seconds
(1200s) is measured from connected_at. When it runs out the row FAILS with
the same honest copy the boot timeout uses - it may still be running and
billing, check the dashboard - and the instance is left alone. Terminating
here would be the worst possible moment for it: a box whose sidecar never
came up is a box the rescue can save nothing from, so the tidy-up would be
pure data loss. The wait for the FIRST connection is bounded by the same
number, because a box whose sshd never answers never earns a connected_at
and would otherwise sit in 'booting' forever.

**The init signal moved from /var/run to /var/lib, and finally has a
reader.** cloud-init has ended with `touch /var/run/manifold-init-done`
since Phase 5 and nothing ever read it. /var/run is tmpfs: a driver-upgrade
reboot mid-setup (a documented, normal event on these boxes) erases the
marker while cloud-init's per-instance stage never runs again, so a rebooted
box would be waited on forever. It is now /var/lib/manifold/init-done. Under
`set -e`, reaching that line is the claim that every line above it
succeeded, which is strictly stronger than cloud-init's own boot-finished -
a reboot rewrites boot-finished at the end of the NEXT boot while the
per-instance script stays incomplete. boot-finished is kept as the FALLBACK
only: marker absent but cloud-init finished promotes the launch with the
failure recorded on the row and in the audit log, because waiting out a
20-minute budget on a box that is as done as it will ever be is just money.

**The shipped setfacl fix was a no-op, and `|| true` hid it.** cloud-init
has run `setfacl -m u:ubuntu:rw /var/run/docker.sock` since the GCE gate,
correctly placed after the docker restart, precisely to repair the
already-open SSH session that authenticated before `usermod -aG docker`.
It never ran: setfacl comes from the `acl` package, stock GCE Ubuntu does
not ship it, so the line was "command not found" - swallowed by its own
`|| true`. That is why no template job could run on GCP. The package is now
installed and BOTH lines echo a WARNING on failure instead of passing
silently. The general lesson, worth more than the fix: `|| true` on a repair
converts "this did not work" into "this is fine", and the one image that
needed the repair is the one image where nobody saw it fail.

**Belt and braces: the gate asks whether THIS session can reach docker.**
Supplementary groups are fixed when a session is established, so the ACL is
the only thing that can repair a live connection - and if it did not apply,
the session is permanently locked out. `test ! -e /var/run/docker.sock ||
test -w /var/run/docker.sock` asks the question that matters (the ACL
answers it, a group list does not) and fails open on a box with no socket.
ONLY on failure does the gate redial, because a redial drops every channel
on the connection - an open terminal, a streaming job.

**Redial is a new primitive on ManagedConnection, and it is not close().**
close() is terminal (_closing=True, supervisor cancelled) with no restart,
and replacing the object in orchestrator.connections would leak a supervisor
that redials forever. redial() closes only the underlying asyncssh
connection, which _supervise is already waiting on: it wakes, reconnects
with the normal backoff, and the object, its state machine, its dict entry
and its host-key pin all survive. Sidecar and model forwards are per-call,
so they are unaffected.

**_sweep_bootstrap asks the init signal itself.** Not because the gate
leaves it false - the gate makes it true for everything it promotes - but
because orphan repair legitimately flips a FAILED row to active whenever the
instance is alive, which mints an active row that passed no gate. Without
its own check, a box that exceeded the provisioning budget would be repaired
to active and then burn its one exactly-once bootstrap marker on a machine
with no /workspace/ephemeral. That is exactly what happened on 2026-08-17:
the script exited 1 with three "No such file or directory" errors, and the
marker then correctly refused the retry that would have saved it.

**The idle sweep skips booting rows.** It judges every CONNECTED instance
regardless of launch status, and the per-launch idle floor is 300s - shorter
than a ~7 minute provision. Premature-active plus the early bootstrap's
touch_activity had been masking that; under the gate a short idle timeout
would have reaped a box mid-setup, with nothing rescuable. The boot and
provisioning budgets own that window; the idle clock starts when the box
becomes usable.

**The boot countdown stops when the boot does.** launch_progress emits
boot_elapsed/timeout/remaining only while the instance is still coming up on
the provider. Once connected_at is set those numbers are counting down a
deadline that no longer decides anything, so they are omitted and
phase_detail says what is actually happening ("SSH is up on <id>; installing
drivers and runtime (180s of 1200s)"). No new phase key and no new payload
key: the vocabulary is unchanged, the strings are honest. The 'active'
detail is no longer "SSH is up; the instance is ready" either - that
sentence names the earlier milestone, and saying it was how a launch
announced itself ready six minutes early.

**Not done, named so it is a choice and not an oversight:** job dispatch
still keys on the CONNECTION being CONNECTED, not on the launch being
active, so a job queued against a provisioning box can still be dispatched
into it. The first-job GPU preflight (a real `docker run --gpus all`) is
what stands between that and a doomed container today, and it is not
nothing, but it is a 180s bound rather than a gate. Widening dispatch to
consult the launch status is a separate change with its own failure mode (an
orphan-repaired box has an 'active' row that proves nothing).

### Addendum (integration review): one asker at a time

The gate ships with two callers - the launch tail's fast-path loop and the
telemetry tick - and it awaits several SSH probes, so they interleave at
every one of them. Both could read the row as still booting, both find the
session locked out of docker, and the SECOND redial would drop the session
the first had just rebuilt. `sweep_provisioning` is now a guard around
`_sweep_provisioning` keyed on instance id; a skipped tick loses nothing
because the other caller is asking the same questions of the same box and
writes what it learns to the row. Pinned by a test that fails (two redials)
with the guard removed.

## 2026-08-19 — Phase 111: the GCP launch form stops making a healthy project look broken

The owner switched the provider toggle to Google Cloud and asked what was
wrong. Nothing was wrong - he has ample quota - and he was about to go
request more of what he already had. The region beside it had defaulted to
asia-east1-a (he is in the US) with a us-central1 price printed next to it.
Everything below is that one screen.

**The reassuring branch was a lie in exactly the case that mattered.** The
old strip filtered quota rows on `limit > 0` and listed whatever survived,
so `NVIDIA_T4_GPUS 8/8` - fully consumed, nothing free - passed the filter
and read as quota you have. The global check tested only `limit === 0`, so
`GPUS_ALL_REGIONS 4/4` skipped the blocking state entirely and fell through
to the same reassuring list. And the threshold was wrong for every
multi-GPU shape: a2-highgpu-8g needs eight, and "limit above zero" says
nothing about whether eight are free. The gate is now `limit - usage <
specs.gpus`, read against the SELECTED GPU and the SELECTED zone's region,
because a quota answer about another shape or another place is not an
answer about this launch.

**Five states, and the whole point is that they do not look like each
other.** No data (nothing rendered, or one neutral line when the read
actually failed), global blocked, regional blocked, cannot tell, healthy.
Only the two blocked states are amber. "Cannot tell" is its own neutral
state - the gating row absent from Google's answer says the number is
missing, not zero - and healthy is the same zinc as the price-basis note
beside it, with the request link demoted out of the call-to-action
position. The old code had three states and two of them could render the
same sentence for opposite facts.

**It never predicts the launch, in either direction.** Not "this will
fail": an instance terminating right now hands the quota back, which is why
the blocked copy names terminating and waiting as remedies beside
requesting more (and names them only when usage is actually above zero -
against a limit of 0 that advice does nothing). And not "this will
succeed": quota is permission to ask. RESOURCE_POOL_EXHAUSTED is a separate
answer Google gives at insert time with quota to spare, so the healthy copy
claims room and stops - "room to ask, not a promise that Google has one
free in this zone".

**Mock mode was rendering a blocker that could not exist.** MockGCPProvider
had no `gpu_quota` at all, so `/gcp/quota` took its `fetch is None` branch
and answered `{"quotas": [], "project": ""}` - no request_url, though the
TypeScript type declared it non-optional. The flagship zero-credential demo
therefore opened on amber "No regional GPU quota here yet" with
`<a href={undefined}>`. That is the hard rule's exact forbidden move:
"nobody asked Google" collapsed into "Google said zero". Both halves are
fixed. The mock now returns roomy fixture rows shaped like Google's (and
the route says `mock: true`, as the listing routes already do, because
agents act on this). A provider that genuinely cannot answer now returns
503 - the same shape the credential-less path already used, which the form
already handles - rather than a number it does not have. `request_url` is
omitted when there is no project id, because that URL without one opens
whichever project the browser used last, and the copy stands on its own
without a link.

**The COMMITTED_ rows were printing a number Google never sent.** Google
fills "no limit configured" with the int64 sentinel 9223372036854775807. It
survives JSON intact and then rounds in the JavaScript float to
9223372036854776000 - which is what the banner was showing the user. Those
rows are gone from the screen (they cannot gate anything anyway), and the
mock fixture deliberately carries one so anything rendering this payload
has to cope with it.

**Only two rows can gate a launch this form produces, and the filter says
why.** PREEMPTIBLE_* cannot, because the GCE launch path sets no
provisioning model - every Manifold launch is on-demand. COMMITTED_* cannot,
because Manifold buys no commitments. That leaves the selected family's
regional metric and the global cap. The comment on the filter names the
reason rather than the rule, so whoever ships spot launches sees that
PREEMPTIBLE_* becomes gating on the same screen. The filtering is
presentation only: `/gcp/quota` still returns every row Google sent, for
agents and for the console link.

**Two new catalog fields, because the alternative was string parsing.**
`quota_metric` and `price_basis_region` ride each GCP catalog entry beside
the existing `price_basis`. The form joins quota rows to the selection on
them. The alternatives were parsing "us-central1" out of the price_basis
prose (breaks the first time that sentence is reworded) or keeping a second
copy of the accelerator -> metric table in TypeScript (drifts from
`gcp_catalog.quota_metric` the first time Google adds a family). A shape
that is not on the shelf gets NO metric rather than one guessed from its
GPU name - the form renders that as "cannot tell", which is what it is.

**The region default gained one step, and Lambda's blast radius is zero.**
Order is now: a region where a filesystem already lives (unchanged - that
is Lambda's deliberate and good behaviour), then the region the listed
prices are quoted in, then the first available. GCP zones arrive sorted, so
the raw first was asia-east1-a; GCP has no filesystems, so the old fallback
always won. The new step keys on `price_basis_region`, a field only GCP
entries carry, and it only ever picks among `regions_with_capacity` - no
capacity is hidden and the dropdown still lists everything. Reusing the
dropdown's own sort would NOT have worked: `/regions?provider=gcp` returns
`name: code`, so its localeCompare is the same alphabetical order.

**The price still shows outside us-central1; one line says so.** When the
selected zone's region differs from the priced one, the note adds "you have
asia-east1 selected, and Google prices per region - Manifold does not have
that region's rate". Suppressing the price was rejected: relative price is
the primary decision variable, and the GPU dropdown renders before a region
even exists. Inventing a regional multiplier was never on the table.

**`zone_to_region` no longer truncates a region.** Blind `rsplit("-", 1)`
turned "us-central1" into "us", which then travelled as the scope label on
quota rows - a place name Google does not have. It now strips a trailing
single letter only, and anything already a region comes back untouched. The
dashboard has the same three-line rule for the same reason.

**Deliberately not built: staleness degradation on the price label.** An
age threshold that flips PRICES_RECORDED amber after N days would be an
invented judgement with no evidence stream behind it until the Billing
Catalog API lands. The printed date is the honest staleness signal.

Verified with the real component in a real browser: the mock backend on
:8123, the static export on :3000, and playwright substituting Google's
answer for the states mock mode cannot reach. All five states plus the
edges (limit 0, no request_url, the int64 sentinel present in the payload,
an 8-GPU shape against 7 free A100s) render as designed, and the GCP
default region lands on us-central1-a against an alphabetical zone list.

## 2026-08-19 — Phase 112: GCP gets persistent storage, and the fake rescue is closed

The owner's GCP boxes were scratch-only: everything died with the machine.
This attaches a Compute Engine Persistent Disk as a data volume, mounted at
`/lambda/nfs/<name>` exactly like a Lambda filesystem. The feature is small.
The thing that had to be built first is not.

**THE FAKE-RESCUE VECTOR, which is the most important paragraph here.**
`sync_ephemeral` ran `mkdir -p <dest> && rsync -a /workspace/ephemeral/
<dest>` with no check that `<dest>` was a mount. `rescue()` sets
`unsaved = []` the moment `synced_to` is set, and the termination safety
hook reads `unsaved` to decide whether destroying a box is safe. So an
UNMOUNTED `/lambda/nfs/<name>` meant: rsync silently creates an ordinary
directory on the auto-delete boot disk, the rescue reports everything saved,
the hook waves the terminate through, and the user's data burns while the
audit log records a successful rescue. The same hazard sat on the job path -
`_pick_dispatchable` dispatches to any CONNECTED instance without consulting
launch status, and on GCE a box is CONNECTED minutes before it is
provisioned, while the job wrapper `mkdir -p`s
`/lambda/nfs/<fs>/task-logs`.

Before this phase that could not happen on GCP, and only by accident:
`sync_ephemeral` raised honestly ("no filesystem recorded") because the
column was always empty there. Populating that column for volumes removes
the accident. So `mountpoint -q` is now asserted before every write MANIFOLD
ITSELF issues to that path - the job wrapper, `sync_ephemeral`, and the file
upload - and it is UNCONDITIONAL, Lambda included, where it converts "the
NFS quietly fell off" from a silent fake-rescue into a loud failure. A
refusal leaves `unsaved` populated, which is exactly what makes termination
stop and ask. `wrap_remote_command`'s `require_mount` has no default: every
caller states out loud whether it is about to write to persistent storage.

**The upload was the site this paragraph originally missed** (found in
review, below). `POST /instances/{id}/files/upload` resolves a relative path
under `/lambda/nfs/<name>` and `sftp_write` calls `makedirs(parent)`, so an
upload into an unmounted volume did not merely land on the boot disk while
the audit row asserted a durable location - it CREATED the mount point, and
`mount_command` then refuses forever to mount over a non-empty unmounted
directory, so one upload made the volume unmountable on that box and failed
every later launch carrying it. Guarded now, through the same
`mount_guard` / exit-78 mechanism, in one orchestrator helper
(`assert_mounted_path`) rather than a second copy of the idea in a route.
The same helper guards the persistent-file BROWSE, where the lie is the
mirror image: an instance's `filesystems` list means ATTACHED on GCP, not
mounted, so listing an unmounted volume answered "zero entries" about a disk
that may be full - an empty list standing in for a failed question.

**One shell detail worth the line, because it was a real bug in the first
draft.** The guard is its own list, ended with `;`, never joined to the rest
with `&&`. Everything after it is one AND-OR list ending in `&`, and `&`
binds the whole list - so `guard && mkdir ... &` backgrounds the guard too,
its `exit` leaves only the background subshell, and the outer shell sails on
into the `while [ ! -f <exit file> ]` wait that nothing will ever satisfy.
A hung SSH command instead of a refusal. The real-shell wrapper tests hang
when this regresses, so they carry a subprocess timeout.

**The launch row's existing `filesystem` column carries the volume name.**
That column never meant "a Lambda filesystem"; it means "the name under
`/lambda/nfs/` where this launch's persistent home is mounted", which a
mounted PD satisfies identically. Ten-plus consumers therefore needed no
change at all: dispatch, task readoption after a restart, the rescue,
relative file routes, resume-after-restart. A separate `volume` column was
rejected for the reason Phase 103 rejected reshaping this column - every
missed fork produces a box claiming persistence it does not have.

**A volume is still not a "filesystem kind".** It never appears in
`/filesystems` (Lambda's registry, left alone), never backs the Storage
page's browser, and never carries a `bytes_used`. Those are things a Lambda
filesystem can answer and a detached Persistent Disk cannot; a `0` there
would assert "empty" about a disk that may be full. `_storage_for` 404s a
volume name, which is an honest refusal rather than a gap.

**`auto_delete=False` is the whole of the attach.** GCE preserves and
detaches a non-auto-delete disk when the instance is deleted, so terminate
needs no provider change and no explicit detach - an explicit pre-delete
detach would only add a window where the instance is alive and
half-detached. The field is set explicitly even though proto3's bool default
is already False. `device_name` is the volume's name because
`/dev/disk/by-id/google-<device_name>` is built from it, and that link -
never `/dev/sdb`, which is enumeration-ordered - is the only device path the
format path will touch.

**The format/mount decision table is a pure module (`volumes.py`), in
data_safety.py's shape.** Inputs: `formatted_at` from SQLite, and one probe
on the box. Two invariants hold it up. mkfs requires BOTH a blank blkid and
a NULL `formatted_at`, read in the same session immediately before the
command. And `formatted_at` is written BEFORE mkfs is issued, atomically
(the UPDATE is conditional on it still being NULL) - which is what makes a
backend restart mid-format safe: the row says formatted, blkid comes back
blank, the table refuses loudly, and the box is untouched. blkid-empty is
the AMBIGUOUS cell, not the safe one, and that refusal can say something
unusually strong: because the record transitions exactly once, such a volume
provably never held user data, which is what makes "delete it and create
another" advice rather than a shrug. A filesystem Manifold has no record of
writing is refused in both directions - mounting it read-write corrupts
foreign data, formatting destroys it - and so is a disk with no volumes row
at all, which is the restored-SQLite case wearing a different hat. `blkid`
exiting 2 ("no signature") is separated from every other nonzero exit,
because `|| true` there would turn "we could not look" into "it is blank"
and then mkfs a disk holding data. That is the same move Phase 110 caught
in cloud-init's setfacl line.

**The gate promotes a volume launch only with `mountpoint -q` verified.**
`_sweep_provisioning`'s existing "promote on incomplete with a warning"
trade is right for a plain box - the warning is the whole cost - and it
INVERTS here: an active row over an unmounted volume is fake persistence,
and jobs would write outputs to the boot disk believing them safe. If the
mount cannot be achieved the launch fails the way `_fail_provisioning`
already does: box untouched, still billing, said out loud. Two additions to
that shape. The volume step runs BEFORE the docker-access check, because a
redial there drops the session and mkfs issued into a session being torn
down would raise out of the gate; a mount is a kernel fact and survives the
redial. And a refusal the table marks TERMINAL fails the launch immediately
rather than billing out the whole provisioning budget to re-learn a state
that provably cannot change by waiting.

**A mount-heal sweep rides the telemetry tick, and it never formats.**
`_reconcile_launches`' orphan repair flips a failed row to active whenever
the instance is alive - right for cost accounting - minting an active row
that passed no gate, and the gate will not re-enter because it exits on
`status != "booting"`. A reboot is the other way in: the mount is
deliberately not in fstab. So the sweep runs the mount half only.
`_prepare_volume(allow_format=...)` has no default, so the two callers say
which they are. A box the heal cannot fix is NOT hidden: the row stays
active because it is alive and billing, an audit row says so, and every job
and sync on it refuses at the mount guard rather than writing to a disk that
dies with the box.

**Admission asks Google, not SQLite.** One aggregated disk lookup answers
exists / which zone / who holds it. The whole history of the provisioning
work is rows drifting from boxes, so a local "attached to X" must never
refuse a launch when X is already gone - if `users` is empty the disk is
free, whatever any row says (pinned by a test with a deliberately stale
row). The remaining race - two launches both reading `users=[]` - cannot be
closed from there and is not pretended away: `RESOURCE_IN_USE_BY_ANOTHER_
RESOURCE` gets its own named refusal instead of the generic error tail. A
refusal names the holder plus that launch row's purpose and creator; GCE's
`TERMINATED` means STOPPED, and a stopped instance keeps its disks, so that
case gets its own sentence rather than "terminate the holder", which would
read as nonsense about a box the dashboard does not show.

**Names are validated against GCE's own charset before they touch
anything.** These are the first user-supplied strings this codebase
interpolates unquoted into shell commands (the rsync destination, the
dispatcher's log paths) and into a device path. Lambda's names arrived from
Lambda's registry; these arrive from Manifold's own route, so the route is
where the charset is proven.

**GET /volumes is sourced from GCE with SQLite as an overlay.** A disk bills
for its PROVISIONED size whether attached or not, so a SQLite-sourced list
would let one bill invisibly forever the first time the data dir was lost.
A disk with no row still appears, flagged as one Manifold has no record of.
The list price is labelled and dated; it is deliberately not wired into
spend.py.

**Deferred on purpose, so the gaps are choices:** resize, snapshots,
attaching existing or unformatted disks, multiple volumes per instance,
Storage-page browsing of a volume (nothing outside the instance can read
one), volume-aware `list_launch_options` (a target row carries
`filesystem_bytes_used`, and a PD cannot report one - a 0 would assert
"empty" and the ranking would then sort on the invention), MCP create/delete
(a volume bills from creation and deletion is unrecoverable; reading is
enough for an agent), and spend integration. Auto-manage, clusters and
capacity watches remain Lambda-pinned and needed no work.

And one gap in the guard itself, stated rather than left to be discovered:
`run_command`, `run_detached` and the terminal run the user's own shell line
verbatim, and are NOT prefixed with the mount guard. They are the documented
raw-shell escape hatch, and editing a line somebody typed is not something a
guard should do. A command typed there can still write to an unmounted path;
what it cannot do is get Manifold to report the result as saved.

`fs_usage`, `fs_delete` and `fs_archive` were deferred out of that list and
are now guarded too, because reading their purposes made the case: usage is
the view people DELETE from, so measuring the boot disk says "nothing here
is worth keeping" about a disk nobody looked at; delete both destroys and
reports success, so a person freeing space would free none and be told it
worked; and an archive is what people take right before terminating a box -
unguarded it hands back a valid, well-formed, EMPTY tar.gz of the data they
were trying to save, and nothing tells them until they need it. Each got its
own refusal sentence rather than a copied one.

The guard is scoped to a path INSIDE a volume. `/lambda/nfs` itself belongs
to no one volume - it is the ordinary directory the mount points live in -
so a listing of the root is not guarded, the same scoping `fs_list` has.

**Not verifiable without hardware, stated plainly.** Every decision above is
pure and pinned by tests, and the transport is not: that `sudo mkfs.ext4 -F`
and `sudo mount -t ext4 -o discard,defaults` actually work over the managed
connection on a GCE box, that the guest agent creates
`/dev/disk/by-id/google-<name>` under the device_name the attach set, that
`blkid -p` and `mountpoint` behave as assumed on that image, and that a
deleted instance really does leave the disk intact and detached - all of
that is real-gate work on a real machine. The mock says exit 0 to everything
by default, which is precisely the lie this phase exists to stop believing,
so the tests that matter use a session that answers honestly.

### What four reviewers found afterwards, and what changed

Phases 110/111/112 were audited by four independent adversarial reviewers.
All four returned FAIL, and every finding below was verified against the
code before it was fixed. Most of them are this file's own truthful-or-absent
rule being broken by the very phases that invoked it, which is why they are
recorded here as corrections to this entry rather than as a new one.

**The claim "every write is preceded by `mountpoint -q`" was false when
written.** The file upload was unguarded (see the paragraph above, now
corrected), and so was the persistent-file browse. Both go through
`assert_mounted_path` now. The docstrings in `volumes.py` that made the
unqualified claim say what is true instead, and name the raw-shell escape
hatch as the exception rather than leaving a reader to find it.

**A launch that answered SSH once and then lost the connection never
settled.** `_sweep_provisioning` returned on a non-CONNECTED connection
BEFORE any budget check, the telemetry tick skipped the gate entirely for
such a connection, and `_await_provisioning`'s own bound fires only while
`connected_at` is NULL - which it is not, once SSH has answered once. The
row stayed 'booting' forever with no `provisioning_timeout` audit row, the
card counted up past its own budget, the supervisor retried forever, the
idle sweep skips 'booting', and the box billed. The budget is anchored in
the ROW (`connected_at`), so it is now spent by the gate with no session at
all, the tick runs the gate before its connected check, and the fast-path
loop is bounded unconditionally instead of only in the never-connected case.

**Queued jobs were dispatched into the provisioning window and killed
permanently.** `_pick_dispatchable` filtered on the CONNECTION, never on the
launch, so on GCE - connected minutes before the volume is mounted - queued
jobs died at the mount guard as a terminal exit-78 failure with no requeue.
The error text saying "if the box is still coming up, requeue in a minute"
was the code describing its own bug. Dispatch now skips an instance whose
launch row is still 'booting'; adopted boxes (no row) are exempt by
construction, the same rule the gate follows.

**A row that vanished mid-boot was never closed.** `_reconcile_launches`
closed only `active` rows on a vanished instance, and both other closers work
through a connection this sweep reaps one loop earlier. 'failed' with the
observed-stop stamps `_wait_until_active` already writes for the identical
situation a few seconds earlier.

**Three routes answered a question nobody asked.** `/gcp/quota` returned
`{"quotas": []}` on every Lambda-only install - the 503 added in Phase 111
only fired for a provider with no `gpu_quota` method, and the real provider
always has one and returns `[]` when it has no project id. `GET /volumes`
and `DELETE /volumes/{name}` asserted knowledge of a Google project they
never contacted ("No data volume named X in this Google Cloud project", and
an empty list the page renders as "No data volumes yet" - on the one
resource that bills whether or not anyone could list it). All three consult
`unconfigured_reason()` now, which already existed and already said the
honest sentence. A test that pinned the empty-list answer as correct was
reversed, with a comment saying so.

**An unprovable claim was attached to destructive advice.** The
interrupted-mkfs refusal said the volume "provably never held any of your
data: delete it and create another". The evidence is `formatted_at` set plus
a blank `blkid` NOW, which is equally consistent with a disk that was
formatted, filled and later wiped externally, or with a by-id link pointing
at a different device - a case the module concedes twenty lines later. The
claim is scoped to Manifold's own records now and the advice keeps its
premise attached. It also no longer contradicts the delete path, which says
plainly that Manifold cannot read a detached disk.

**And the smaller ones, each an instance of the same rule.** The
volume-holder refusal collapsed "could not check the holder" into "the
holder is running" and then gave advice that only works for a running
holder; it has three branches now. The delete 404 built its "Have:" list
from SQLite while the sentence claimed to enumerate the Google project (live,
it declared a volume absent and then listed that same volume) - it says
whose list it is reading. `GET /volumes` carries the `mock` flag every
sibling agent-facing route carries, because the MCP tool relays the body
verbatim and an agent in the zero-spend demo was reporting disks billing at
$10-20/month that do not exist. `MockGCPProvider` held REGIONS where the real
provider yields ZONES, so every option the Volumes panel offered was rejected
with "'asia-east1' is not a GCE zone" and the phase-112 UI had no working
end-to-end path that costs nothing; the seeded demo disk had no SQLite row,
so it rendered as "not created by Manifold - unusable here". Both fixtures
are fixed, and mock mode writes rows for its own fixture disks. The provider
`delete_volume` call is wrapped in the same `ProviderUnavailable`/
`ProviderError` translation as its three siblings (a failed GCE delete was
an unhandled 500). Volume audit rows carry the real caller. The refusal text
said "1-63 characters" while the regex requires 2-63. And the
provisioning-timeout message said "answered SSH but did not finish
provisioning" for `signal == "unknown"`, which means "we could not ask" - a
distinction the signal function goes out of its way to preserve and the
message threw away.

## 2026-08-24 — A GPU workspace is one machine until inter-node networking exists

**Decided:** New launches through the legacy `/clusters/launch` contract are
single-instance GPU workspaces. `node_count` remains in the request for
backward compatibility, but every value other than exactly `1` is refused
before provider discovery, policy/budget work, a database row, or any spend.
The dashboard and MCP descriptions now say “GPU workspace,” remove the node
count control, and explain that tensor/pipeline parallelism can use multiple
GPUs *inside the chosen machine*. Existing multi-node rows remain listable and
terminable so this correction does not strand billing infrastructure.

**Why:** The former screen defaulted to two nodes and advertised elastic
multi-node inference/training, while all three distributed templates explicitly
refused their worker paths because Manifold has no secure inter-instance
rendezvous or data plane. A two-node 8x H100 selection could therefore advertise
roughly twice the real per-node burn without producing the compute substrate it
promised. The truthful useful capability already present is a single multi-GPU
node, including 8-GPU tensor-parallel serving and framework-managed single-node
training.

**Rejected:** Silently coercing `2` to `1` would change both topology and spend
semantics without consent. Leaving the controls disabled-but-visible would keep
the false product promise. Connecting public instance ports merely to make the
label true would recreate the unauthenticated Ray/vLLM/torchrun exposure removed
in Phase 74.

**What makes multi-node eligible to return:** a designed private/managed data
plane, authenticated head discovery and rendezvous, explicit port policy,
worker bootstrap and membership, failure/rollback semantics, distributed job
readiness, cost attribution, and real-provider end-to-end tests. Until those
exist, the capability is absent rather than aspirational.

## 2026-08-24 — Runs get immutable capsules; task history stays operational

**Decided:** Every newly submitted job atomically creates a SHA-256-verified
run capsule containing the normalized parameters, parameterized and rendered
template snapshots, image reference/digest when known, requested environment,
mounts, dependency evidence, caller-provided source revision, and input hashes.
Dispatch reconstructs the job from that frozen specification, so editing or
deleting a template while a task waits cannot change what eventually runs.
Settlement inserts a second hashed record exactly once with status, timestamps,
instance/launch facts, observed image digest, logs and their hash, output paths,
explicitly uncaptured output checksums, runtime, and known cost. Unknown facts
remain null or explicitly `not_captured`; they are never reverse-engineered.

Capsules and terminal results are append-only tables with no update or delete
surface. Clearing mutable job history still deletes the task rows and their
operational logs, but the capsule archive and its immutable log copy survive.
Pre-existing jobs remain honest legacy rows with no capsule rather than gaining
synthetic provenance after the fact.

**Replay semantics:** Replay always creates a new capsule linked through
`parent_capsule_id` and executes the frozen workload. It does not reattach the
old dependency wait graph: those task rows may be gone, and lineage captures
the causal relationship without making the new workload wait on history. An
original manual target must still be connected or replay returns a conflict;
Manifold does not silently move a pinned run. Auto-managed replays retain the
captured GPU, region, and filesystem request and pass through the normal launch
guards again.

**Why two records instead of one mutable JSON document:** Submission evidence
must exist in the same transaction as the queue row, before any dispatcher can
observe it. Runtime evidence does not exist until settlement. Separate
insert-only rows preserve both truths without an `UPDATE` exception that would
make “immutable” depend on caller discipline. Their canonical-JSON hashes make
accidental database corruption or manual tampering visible through REST, MCP,
exports, and the Jobs UI.

## 2026-12-10 — Phase 114: serving, multi-cloud and endpoint-registry foundations

One phase, several decisions. Each is recorded separately below because each
had a real alternative.

### HF_TOKEN reaches a container through a 0600 env-file, and nowhere else

**Decided:** A template may declare `secret_env: [HF_TOKEN]`. The allowlist
has one entry, and no other `.env` key can be named. At dispatch the backend
writes `HF_TOKEN=<value>` over SFTP to `/tmp/manifold-secret-<task>.env`. The
file is created exclusively (`O_CREAT|O_EXCL`) with mode 0600 set at create
and again by an explicit chmod. `docker run` gets `--env-file <path>`. Four
independent paths delete the file:
1. an instance-side watcher that removes it once `docker inspect` sees the
   container (docker reads `--env-file` while parsing flags, before the pull);
2. an EXIT trap in the detached runner, for when docker dies first;
3. the backend's `finally` after the run settles;
4. `/tmp` dying with the box.
The boot-race retry re-delivers the file, because path 1 already deleted it.

The value never enters `tasks.parameters`, the rendered YAML, run capsules
(only the NAME is frozen), the audit log, the docker argv, SSH command
strings, or job logs. A regression test dumps every byte of SQLite and checks
each of those surfaces for a sentinel. A value containing whitespace or
control characters is refused without being echoed, because a newline in a
docker env-file forges a second variable. `env:` may not set `HF_TOKEN` at
all.

**Alternatives:**
- `-e HF_TOKEN=...` on the docker command line: it would show up in the
  task log (the dispatcher logs the command), in `ps` on the instance, and
  in `docker inspect`.
- Baking the token into cloud-init: it would sit in provider-side user-data
  for the life of the instance.
- A general secrets passthrough: one allowlisted key is a policy anyone can
  audit; "any .env key a template asks for" is an exfiltration channel
  through a custom template.

### Every cloud counts against the account's limits (reverses Phase 102)

**Decided:** `_guard_capacity` counts live instances on EVERY registered
provider, plus account-wide pending rows. The target provider is listed
fresh, and a failure there refuses the launch, as before. For the other
providers:
- **Unconfigured** (`unconfigured_reason()`, or a `manifold/not-configured`
  error): nothing can be running there, so the DB-tracked rows are the
  floor. A warning is raised only when such rows exist.
- **Listing fails for any other reason:** the count falls back to the
  launches Manifold still tracks there (status launching, retrying, booting
  or active, with an instance id). The response carries
  `cross_provider_warning` and an audit row
  (`capacity_cross_provider_unverified`) says the count was a floor.
- **Never** read as zero.

**Why:** The limits are the owner's bill. A GCP box running while a Lambda
launch is judged against "0 running" is the exact under-count the budget
guard exists to prevent. Phase 102 kept the clouds separate so an expired
ADC could not veto Lambda launches. The DB floor keeps that property: an
unreachable cloud does not block, but it is not erased either.

### Scratch-instance serving is opt-in per mount, and the mount guard is unchanged

**Decided:** Two volume flags.
- `fallback_ephemeral`: only for `{persistent}/cache/...` mounts. With no
  filesystem, the mount lands under `/workspace/ephemeral`.
- `optional_persistent`: requires `read_only`. With no filesystem, the
  mount is omitted.

A template runs on a box without a filesystem only if every `{persistent}`
mount declares one of the two. The task records `storage_mode`
(`persistent`, `ephemeral_cache` or `scratch`), and the job log says the
weights die with the box. When a filesystem IS attached, the
`mountpoint -q` guard runs exactly as before, and a test asserts it.

**Why not "fall back for any mount":** A writable output mount that silently
moves to scratch turns a crash-proof run into one whose results vanish at
teardown. Caches are safe to lose; outputs are not.

### Servers coexist by port; `role` decides what a server is

**Decided:**
- Ports may be `{{param}}` placeholders that name an integer parameter.
  They are resolved per task, validated to 1024-65535 at enqueue, and still
  published only on `127.0.0.1`.
- Per instance: one batch task at a time (unchanged). Servers coexist when
  their ports differ, and registered endpoints hold their ports too.
- A port collision is refused at enqueue for targeted tasks (409). An
  untargeted task stays queued instead of dying at docker bind.
- A server that publishes nothing (Ray) takes a single "portless" slot.
- `role: server|batch` is explicit on the four server templates. It is
  inferred from `ports` otherwise.
- The load-time check accepts any real port, so a pre-114 custom template
  with port 80 still lists, and its enqueue refusal says why.

**Why:** The `port` parameter was cosmetic. vllm-serve listened on it while
docker published 8080, so a non-default port was unreachable. A Ray head
publishes no port, so "server = has ports" made it a batch job, which pins
its box against the idle sweep AND defers the max-lifetime ceiling, forever,
because a Ray head never exits.

### One endpoint registry; registered endpoints get a bounded loading grace

**Decided:** `serving.list_serving_endpoints` merges running template
servers (with their resolved ports) and `registered_endpoints`. It is the
single source for:
- `GET /instances/{id}/model` (now takes `model_id`/`port` and lists
  `endpoints`)
- chat
- brains (`instance:<id>` for the first endpoint, `instance:<id>:<port>`
  for the rest)
- Autopilot
- the subagent registry
- the idle sweep

`sync_subagent_endpoints` reconciles the in-memory registry after a restart,
after registration changes, and on every idle sweep, because a reconnect
replaces the connection object. It never raises.

A registered endpoint that is not answering protects its box as "loading"
only for `idle.registered_endpoint_loading_grace_seconds` (default 3600)
from registration. Re-registering restarts that window.

**Why the grace:** A template server's loading window ends when its
container dies. A registration has no such signal, so a crashed hand-started
server would otherwise read as "loading" forever and keep a GPU billing.
That is the Phase 90 hole, reopened.

### A task's cloud is frozen at submission; clusters follow the default

**Decided:** Auto-managed tasks and capacity watches resolve their provider
when they are created (the explicit one, else the account default) and store
it (`tasks.provider`, `watches.provider`). `_auto_launch`, the watch checker
and Autopilot launch on that cloud. A flip of the default afterwards moves
nothing, which is the Phase 102 promise, kept by recording the choice rather
than hardcoding Lambda. `/clusters/launch` now resolves the provider like
`POST /instances` does: explicit wins, otherwise the default.

### GPU memory comes from the catalog, never the type name

**Decided:** `parse_vram_gb` reads `gpus * gpu_ram_gb` from the provider's
catalog first, then a count at the head of the description ("8x A100 (40 GB
...)"). It returns None when either half is unknown. It never parses the
instance-type NAME. `gpu_(N)x` was Lambda's naming convention read as a
hardware fact, and it read every GCP type as unknown, or would have read a
lookalike name as wrong. `/estimate` and `/estimate/model-fit` take
`provider`.

### Bootstrap argv: a stray token shifted three templates by one slot

**Decided:** Removed the leading `manifold` token from the `-c` argument tail
of vllm-cluster, ray-cluster and deepspeed-cluster, and gave vllm-cluster
`entrypoint: python3`, as vllm-serve has. With the token, `sys.argv[1]` was
the literal "manifold":
- vllm-cluster asked vLLM to serve a model named "manifold";
- ray-cluster's `role` check refused every launch as an unsupported worker
  join;
- deepspeed-cluster's `nnodes` check refused every run as multi-node.

New tests execute each script on the tokens of the RENDERED docker command,
which declaration-order tests cannot catch.

### The chat read tool confines the REAL path on the instance

**Decided:** `read_file` runs `readlink -f` on the instance and reads only
if the resolved path is still under `/lambda/nfs/` or
`/workspace/ephemeral/`. Exit 3 means it escaped. The lexical check stays
as a first filter. The chat tool's `run_job` pins the job to the chat's own
instance, records the principal, and refuses a port that box already
serves.

**Why remote:** Only the instance's filesystem knows where a symlink points.
A backend-side `realpath` resolves against the wrong machine.

### Mock GCP's catalog IS the shelf

**Decided:** `MockGCPProvider` builds its types from `gcp_catalog.SHELF`
through the same `shelf_spec` the real provider uses. The mock had drifted:
it offered a type the shelf does not (`g2-standard-12`) and priced a T4 at
35c/hr against the shelf's 73c. Every mock-mode guard and estimate test was
pricing machines that the real provider prices differently.

## 2026-12-10 — Phase 115: the model serving compiler and one-call deploy

`POST /models/plan` turns a model name into a serving plan; `POST
/models/deploy` queues it through the guarded paths. Each decision with a
real alternative is recorded below.

### The compiler is pure arithmetic, and says so

**Decided:** `model_compiler.py` does no I/O. Given model metadata, a
request and a list of machines, it returns a plan:
- **KV cache per token:** `2 x layers x kv_heads x head_dim x dtype_bytes`
  (exact GQA). MLA models (DeepSeek, Kimi) use `layers x (kv_lora_rank +
  qk_rope_head_dim) x dtype_bytes`, the latent vLLM caches. Without a
  config the cost is a heuristic and is labelled `heuristic`. Sliding-window
  layers are costed at full context, an upper bound, with a note.
- **Verdict:** `fits` (the target context for the workload's concurrency),
  `tight` (at least one full sequence), `no`, or `unknown` (any input
  missing). Every budget carries a `basis` beginning "arithmetic, not a
  measurement", or naming the missing input.
- **FP8 KV:** only on Hopper, Ada or Blackwell, and only when the target
  context is 32K or more, or when it turns `no`/`tight` into something
  better. The generation is detected from the GPU name and is `None` when
  unrecognised, never guessed.
- **Tensor parallel:** the largest size up to the GPU count that divides
  both the attention-head and KV-head counts (vLLM's rule). Leftover GPUs
  become data-parallel replicas (`--data-parallel-size` /
  `--dp-size`), not idle GPUs.
- **Engine:** llama.cpp for GGUF; SGLang for `swarm` on a model type it
  supports (RadixAttention prefix sharing); vLLM otherwise.
- **Ranking:** connected instances that fit, then verdict, then whether
  the machine meets the target context (one that fits only by cutting an
  agent's 32K to 9K loses to one that holds it, and the plan names the
  cheaper option), then capacity, then $/hr. Capacity is claimed only for Lambda, whose catalog lists regions
  with capacity. Other clouds say `unknown` (Phase 110). A type that
  policy.yaml refuses is ranked with its reason in `blocked` but never
  chosen.

**Why pure:** the same function serves the route, the MCP tool and the
tests, and a plan has no way to spend.

### The agent recipe table, and two deliberate deviations from the brief

**Decided:** Tool-call and reasoning parsers per family, for vLLM and
SGLang separately (their names differ: vLLM `hermes`/`deepseek_v3`, SGLang
`qwen25`/`deepseekv3`). A known `model_type` from config.json decides
alone. Name aliases are consulted only when the type is unknown, because a
fine-tune's name can say "llama" over a Mistral config. An unknown family
falls back to `hermes` with `parser_confidence: "fallback"` and a warning,
and lowers the plan's confidence.

Deviations from the Phase 115 brief:
- **GLM-4.5 reasons through `glm45`, not `deepseek_r1`.** vLLM and SGLang
  ship a dedicated `glm45` reasoning parser for this family.
- **gpt-oss uses tool parser `openai`** with reasoning `openai_gptoss` on
  vLLM, and `gpt-oss` for both on SGLang. The brief listed only
  `openai_gptoss`.

**Not verified on hardware:** the parser names come from what the engines'
parser registries are known to contain. None was checked against a running
install this phase. The readiness probe below catches a wrong one on a
real server.

### `--trust-remote-code` is denied even with no policy.yaml

**Decided:** Remote code is requested through ONE parameter,
`allow_remote_code`, which vllm-serve and sglang-serve declare. No
`extra_args` allowlist carries the flag. `Orchestrator.guard_remote_code`
refuses it (403, audited `remote_code_refused`) unless policy.yaml says
`launch: {allow_remote_code: true}`. A role block may set it to false; it
can never grant it. An allowed request is audited too
(`remote_code_allowed`).

The guard runs at `POST /tasks`, run-capsule replay and `/models/deploy`
(before any launch). It runs again in the dispatcher just before the
container starts, because the policy may have changed since enqueue, and
the queue has callers (Autopilot, chat tools) that never asked.

**What it does not cover:** a custom template is arbitrary code by design.
One that hard-codes `--trust-remote-code` in its command is gated only by
who may save templates. The guard covers the parameter, which is every
bundled path, and treats any value that is not plainly off (a custom
template may declare it as a string) as a request.

**The asymmetry:** every other policy rule is permissive when policy.yaml
is missing. Remote code is not. A missing file means "no reviewed limits on
launches", not "run any model repo's Python on my GPU box with HF_TOKEN and
the persistent filesystem in reach". Permitting it takes a line someone
wrote and someone can review.

### Deploys pin the HuggingFace commit; llama.cpp cannot

**Decided:** The inspector reads the repo's commit sha from the HF API and
then reads config.json AT that sha, so the metadata and the pin describe
the same files. vllm-serve and sglang-serve receive `revision` (`--revision`,
plus `--tokenizer-revision` on vLLM). llama.cpp's `-hf repo:quant`
downloads main and has no revision flag. Its plans say
`revision_pinned: false`, with a warning that the recorded sha is what main
was at planning time.

A deploy's run capsule gets a `model` block: model id, source, sha,
revision, `revision_pinned`, gated, engine, workload and purpose. The block
is added only when present, so every other capsule keeps the exact shape
and hash inputs it had.

### Deploy binds a server to its launch, not to auto-manage

**Decided:** `auto_launch=true` calls `orchestrator.request_launch` (budget,
concurrency and policy.yaml all apply), then enqueues an ordinary task with
`tasks.target_launch_id`. The dispatcher:
- runs it only on that launch's instance, once the launch is `active`;
- fails it with the reason if the launch ends first (checked every tick,
  including when nothing is connected).
Without `auto_launch` or `target_instance_id`, a deploy uses the best
connected instance or refuses with a 409 naming what it would launch. A
deploy never launches implicitly.

**Alternative:** auto-managed tasks, the existing launch-then-run path.
Rejected because auto-managed jobs run one at a time on their own box, and
an auto-owned box is exempt from the idle sweep and the active ceiling. A
server never exits, so it would hold the lifecycle forever on a machine
nothing watches for idleness.

### Agent readiness is a real tool call, run once per ready transition

**Decided:** `dispatcher.model_ready(..., agent_probe=True)` (the model
status route and the MCP `get_model_status` tool) starts ONE background
request the first time it sees the server answering:
- one tool, `tool_choice: "auto"`, `max_tokens: 64`, temperature 0,
  `chat_template_kwargs: {enable_thinking: false}`;
- 60 s timeout.
`agent_ready` is true only when the server returned a call to that tool
with JSON-object arguments, extracted by its own parser. Each failure
leaves it false and says which in `probe_error`:
- timeout or HTTP error;
- text answer;
- call left in the text (parser mismatch);
- budget spent reasoning.
Not yet tested is `null`, never `false`. A probe that got no answer
(timeout, HTTP error) leaves `tool_calling_verified` null: undetermined,
and still not agent-ready. `reasoning_detected` and `reasoning_inline` are
set only when reasoning is SEEN, because the probe asks hybrid thinkers to
skip thinking and a reply without any proves nothing. `reasoning_inline`
flags `<think>` arriving in the content (no reasoning parser splitting
it). `context_window_reported` is the
server's own `max_model_len`, or null. The verdict is dropped when the
server stops answering, so a restart is re-verified.

**Why `auto`, not `required`:** `required` is satisfied by constrained
decoding without exercising the tool parser, which is the thing most
likely to be misconfigured.

**Why opt-in per caller:** chat, the OpenAI proxy and the idle sweep also
call `model_ready`. Their traffic is the user's, so they never start the
probe.

### llamacpp-serve runs a floating image tag, and says so

**Decided:** `ghcr.io/ggml-org/llama.cpp:server-cuda`, with
`entrypoint: /bin/sh`. The script refuses (exit 64, before llama-server
starts):
- any absolute path that is not a `.gguf` under `/data/models`;
- `..` anywhere in the path;
- a cache type outside f16/bf16/q8_0/q4_0, or a bad flash-attn mode.
`ctx_size` is the TOTAL KV context across `--parallel` slots, so the
compiler passes per-sequence context x slots. `--n-gpu-layers 999` keeps
every layer on the GPU.

**The tag floats:** `server-cuda` is rebuilt from llama.cpp's master, as
`vllm/vllm-openai:latest` is. A run is therefore not reproducible from the
template alone. The run capsule records a digest only when the docker pull
log reports one, or when the image is pinned by digest in the template.
Pinning a tested digest is the follow-up once the template has run on
hardware.

### Template defaults and fixes

- **`max_context` defaults to 32768** on vllm-serve and sglang-serve
  (agent work, per the brief). **Risk:** a 16-bit 8B model on a 24 GB card
  has room for less. Llama-3.1-8B on an A10 needs about 4.3 GB of KV cache
  for one 32K sequence and has about 3 GB, so vLLM refuses to start. Plans
  lower the context per machine; a hand-run vllm-serve on a small card
  must now set `max_context`.
- **Speculative decoding** passes `--speculative-config` JSON. vLLM removed
  `--speculative-model` and `--num-speculative-tokens`, so the old flags
  failed on current images.
- **SGLang LoRA** passes `--max-loras-per-batch`. SGLang has no
  `--max-loras`. Not yet verified on hardware.
- **`extra_args` is shlex-split** in both the dispatcher's validator and
  the bootstraps. The two must tokenize identically, or the validator
  checks different tokens than the server receives. An unbalanced quote is
  refused, never guessed at.
- **The safetensors dtype table** gained I32/U32 (4 bytes), I64/U64 (8),
  I16/U16 (2), BOOL and F8_E8M0 (1). AWQ/GPTQ packed weights were costed
  at 2 bytes, half their size.

## 2026-12-10 — Pre-merge review of phases 113b, 114 and 115, and the fix pass

Before these three phases were merged to main they were reviewed
independently, and the review changed what was merged. This entry says how;
the entries after it, one per fix group, say what was decided and why.

**The review.** Ten reviewers each took one risk area of the diff
`fc6fe01..8233e89`: secrets and exposure, guard placement and RBAC,
truthfulness of payloads, dispatcher state, template argv, compiler
arithmetic, data integrity, and three gaps a completeness pass named
afterwards (capsule cost on polled paths, unchanged dashboard code
against changed backend contracts, MCP parity). Every finding rated
important was then attacked by two skeptics, one tracing the path from a
real entry point and one looking for a guard that made it moot. About 40
distinct defects survived both.

**The fix pass.** The defects were split by file ownership into groups
(compiler, templates, dispatcher, routes, dashboard, then a second round
for what crossed group lines), each fixed in its own worktree with a
regression test per fix. Each group's work was then checked by two
adversarial verifiers (does the fix close the finding; did it break
anything) and repaired once.

**What this cost and what it bought:** the phases were "done" with a green
suite (1612 passed). The combined fix commits add about 315 tests. The
defects that mattered most were not arithmetic slips. They were places
where two correct pieces met:
- a template parameter that became an engine flag, past the Phase 115
  remote-code gate;
- a deploy that launched a GPU and then refused to queue the job;
- "this cloud sells that type here" read as "it has capacity now";
- an owner secret (HF_TOKEN) deliverable to a container an operator wrote;
- LoRA and `served_model_name` servers that the proxy could not address.

**Rule adopted:** a phase is reviewed by someone who did not write it,
against the code and a running mock backend, before it is merged. A green
suite written by the author of the change is evidence the author's model
of the change is self-consistent, and nothing more.

**Known open after the fix pass** (each is in the entry of the group that
found it, with the reason):
- `lora-merge` and `llm-eval` still load with `trust_remote_code=True`
  outside the Phase 115 gate. Changing two hardware-validated scripts
  needs a GPU run.
- `lookup_weights_gb` (model-fit) still mis-sizes packed-quantized
  weights; the compiler path does not use it.
- Two reasoning-parser and fp8 load-peak claims about vLLM could not be
  confirmed from its source and were not acted on.
- A custom template saved while the unmerged 114/115 branch was running
  in team mode can still hold `secret_env`; nothing saved after the fix
  can.
- Every engine-specific rule the fixes encode (vLLM, SGLang and llama.cpp
  memory and capability checks) was read from the engines' source, not
  run on hardware.

## 2026-12-10 — Pre-merge fix pass (routes): deploy, replay, capsules and the planner's view of a connected box

An independent review of phases 113b, 114 and 115 confirmed the defects
below. Each fix has a regression test in
`backend/tests/test_premerge_routes.py`.

### A deploy refuses before it launches, never after

**Decided:** In `POST /models/deploy`, the model lookup for a supplied plan
(which is also where a local path outside `/data/models` is refused) and
the capsule's model block are built before `request_launch` is called.
Nothing that can raise a 4xx runs between the launch request and the
enqueue.

**Why:** the lookup used to run after the launch. A 422 there left a
booting, billing machine with no task, and with the default concurrency of
1 it also held the only slot, so the corrected retry was refused.

**Alternative rejected:** catch the error and cancel the launch. A launch
that should never have started still writes audit rows, calls the
provider and can bill a minute. Ordering the checks costs nothing.

### What a deploy capsule says about the commit

**Decided:** `run_capsules.model_pin` builds the four pin fields:
- `hf_commit_sha` is the commit the server is told to load. A 40-hex
  revision is that commit. A branch or tag is `null`, because what it
  points to when the server downloads it is not known here. With no
  revision the server downloads main, and this is what main was when
  Manifold looked.
- `revision_pinned` is true only for a full commit id.
- `hf_main_sha` (new) is what the lookup saw, or `null`. It is never
  presented as what is served.
- A local path records no commit and is never pinned.
The markdown export decides from the revision itself, not from the stored
flag.

**Why:** with a supplied plan, `hf_commit_sha` came from a fresh lookup
and `revision` from the plan, and `revision_pinned` was `bool(revision)`.
The export then called the wrong commit, or a branch name, "the pin".
This supersedes the field meanings in the Phase 115 entry "Deploys pin the
HuggingFace commit". One assertion in `test_model_deploy.py` pinned the old
meaning and was changed.

**Why the export ignores the flag:** capsules are append-only, so one
written before this fix keeps its wrong flag forever. Reading the revision
corrects every export, old and new.

**Alternative rejected:** resolve a branch to a commit at deploy time. It
is a network call on the deploy path, and it still races the server's own
download.

### Replay keeps a launch binding, or refuses

**Decided:** `POST /run-capsules/{id}/replay` carries
`environment.target_launch_id` into the new task and the new capsule, and
passes the capsule's `model` block along. If the launch no longer exists
or has ended, replay returns 409 naming the launch and how it ended. A
launch that is still coming up is accepted, and the dispatcher waits for
it as it does for the original deploy. A replay pinned to an instance
(directly, or through an active launch) gets the same port-collision 409
as `POST /tasks`.

**Why:** the binding was dropped, so the replay became a floating manual
job and started the model server on whatever connected box was free. That
contradicts "Manifold does not silently move a pinned run".

**Why not launch a replacement:** replay does not spend. Serving the model
on a new machine is a new deploy, through the launch guards.

### Every enqueue builds a capsule, and a test reads the source

**Decided:** Autopilot's `run_job` and the chat tools' `run_job` now pass
a capsule built by `run_capsules.manual_job_snapshot`.
`test_every_enqueue_call_in_the_backend_passes_a_capsule` parses `app/`
and fails on any `.enqueue(template=...)` call without `capsule_snapshot`.

**Alternative rejected:** build a default capsule inside `queue.enqueue`
when none is passed. Only the caller knows the environment facts (the
target, its launch), and the queue would need the template registry.

### Removing a queued job settles it as skipped

**Decided:** `db.delete_task` settles a queued task as `skipped` with the
error "removed from the queue before it ran", writes the capsule result,
then deletes the row. A capsule that has neither a result nor a task row
(left behind by earlier builds) lists as `removed`.
`GET /run-capsules/{id}` now carries `task_present`, and the export says
the task was removed and will never settle.

**Why `skipped`, not a new status:** `skipped` already means "never ran
and never will", and the reason says why. A new terminal status would have
to be taught to history clearing, the dependency gate and the dashboard.

**Why `removed` for old orphans, not a synthesized result:** what happened
to those tasks is not known. A result row written now would be
reverse-engineered evidence, which the capsule decision forbids.

### The capsule list reports result integrity

**Decided:** `GET /run-capsules` rows carry `result_integrity_verified`
(`null` while there is no result) and take `status` from the hashed result
record, not from the `status` column that sits outside the hash.

### Text that cannot be stored is refused up front

**Decided:** `run_capsules.storable()` checks that a submission encodes as
UTF-8. `POST /tasks` and `POST /models/deploy` return 422 before anything
is read, planned or launched.

**Why:** JSON can carry half a surrogate pair as an escape. The capsule
hash and the SQLite write both failed on it, as an unhandled 500.

### The planner's view of a connected box

**Decided:**
- **Per-GPU VRAM is the telemetry figure, undivided.** A telemetry row is
  one sample of the whole box and its VRAM columns are the MAX across
  cards, so `vram_total_mib` is already one card. Dividing by the GPU
  count sized an 8-GPU box at one eighth.
- **A box is busy when anything is known to be on it:** a running task, a
  registered endpoint, an unsettled detached run, or a fresh sample with
  at least 1 GiB held on a card.
- **Free memory on a busy box is the busiest card's free memory**, the
  least any card has.

**Why 1 GiB:** an idle card's driver baseline is far below it and no model
server loads into less. **Risk:** a desktop session or a small helper
process under 1 GiB is not noticed, and a box with a stale sample and no
registered work is still planned as empty, because nothing says otherwise.

**Follow-up (model_compiler.py):** the compiler caps a whole
tensor-parallel replica at that one-card free figure. It is conservative
(a false "no", never a false "fits"), and should become `tp x free`.

### Policy is judged in every region a type can launch in

**Decided:** `_policy_block` takes the region list and returns the refusal
and the regions that pass. A type is `blocked` only when every region is
refused. `/models/deploy` passes its named `region` into the plan, so
policy is judged there, as `request_launch` judges it. A type with no
region to judge gets only the rules that do not depend on a region.
`auto_launch` with no region picks the first one policy allows.

**Why:** judging by the first region marked a type "policy refuses it"
when the next region was allowed, and a deploy naming the allowed region
was refused while `POST /instances` accepted the same launch.

### GCP prices keep their label in plans, and auto_launch lands where the price applies

**Decided:** every dated list price in a plan carries `price_basis` and
`price_basis_region` (each candidate, the chosen hardware, and top level
beside `hourly_cost_usd`). The fields are absent where the price is live.
`auto_launch` with no region prefers a zone in the price-basis region,
after capacity and policy. A launch in a named region outside it adds a
sentence to `warnings`.

**Why:** GCP zones arrive sorted, so the raw first was `asia-east1-a`
beside a us-central1 price, the bug Phase 111 fixed in the launch form.

**Why the label is added in the route:** `HardwareOption` has no field for
it and the compiler is pure. The label is a fact about a provider's
catalog, read from the same constants `/instance-types` uses.

## 2026-12-10 — Pre-merge fix pass (routes), verifier follow-up

Two verifiers attacked the routes fixes above. These entries record what
changed in the follow-up commit. Regression tests are in
`backend/tests/test_premerge_routes.py`.

### Unaccounted GPU memory is reported as seen, never blamed on anyone

**Decided:** when a fresh telemetry sample shows at least 1 GiB held and
no task, endpoint or detached run is on the box, the plan's note reads
"GPU memory is in use that no task, endpoint or detached run Manifold
tracks accounts for (seen in the last telemetry sample)". The box is
still treated as busy, exactly as before.

**Why:** the first wording was "held by work Manifold did not start".
Manifold cannot know that. A sample stays fresh for two minutes, so the
memory can belong to a Manifold job that ended after the sample was
taken. It can also come from `run_command` or the terminal, which are
Manifold's own doors but are not tracked as occupants. Naming a cause
that is only a guess breaks "every field is truthful or absent".

**Alternative rejected:** drop the note and keep only the verdict. The
reader then sees a smaller box with no reason given.

### Mock mode's stock sidecar is not evidence that a box is occupied

**Decided:** `create_app` sets `demo_telemetry = True` when mock mode
builds its own sidecar (`mock=True` and no `sidecar_factory` passed in).
With that flag set, `_existing_options` does not infer "memory held" from
a telemetry sample. A running task, a registered endpoint or a detached
run still makes a mock box busy. An app that was handed its own sidecar
(real mode, and every test harness) has its telemetry read as a
measurement.

**Why:** `MockSidecarClient.metrics()` draws a sine wave of 4 to 18 GiB
"used" so the dashboard chart moves. It measures nothing. Read as a
measurement, it made every idle mock box busy 30 seconds after connect,
and the documented mock deploy went from 202 to 409 with a note about
memory that does not exist.

**Alternative rejected, for now:** make the mock sidecar report an idle
card unless a task is running. That is the cleaner fix, but
`sidecar_client.py` belongs to another fix group in this pass. When it is
done, the flag and its one use can be deleted.

**Alternative rejected:** lower the bar for mock mode with a bigger
threshold. Any threshold under 18 GiB still trips on the wave, and one
above it would be a number chosen to dodge a fixture.

**Risk:** tests built with `deploy_client` inject their own
`MockSidecarClient`, so they do not exercise this flag.
`test_an_idle_mock_mode_box_is_not_planned_as_busy` builds the app the
way `MANIFOLD_MOCK=1` does, and is the test that covers it.

### A price quoted inside a sentence carries its label in the sentence

**Decided:** the 409 from `POST /models/deploy` that suggests
`auto_launch=true` builds its price with `_price_phrase`. A GCP price
reads "$2.00/hr list price for us-central1, not a live rate". A Lambda
price, which is the live catalog price, is quoted bare.

**Why:** `price_basis` is a field on a plan row. An error sentence has no
fields, so the caller saw a dated list price as if it were a live rate.

### The open half of the busy multi-GPU finding is held by an expected failure

**Decided:**
`test_a_busy_multi_gpu_box_is_not_capped_at_one_cards_free_memory` is
marked `xfail(strict=False)` on the routes branch. It fails here because
`model_compiler.py` caps a whole tensor-parallel replica at one card's
free memory, and that file belongs to the compiler fix group. With the
compiler group's fix merged the test passes (it then reports XPASS) and
the mark should be deleted.

**Why not work around it in the route:** the route already passes what
the compiler fix expects, one card's free memory. Multiplying it by the
GPU count in `main.py` would be wrong for a replica that uses fewer cards
than the box has, and would double count after the merge.

**Why a test and not only a note:** a note in a report is read once. The
suite line "1 xfailed" is seen on every run until the fix lands.

## 2026-12-10 — Pre-merge fixes: the serving compiler (Phase 115 review)

An independent review found plans that said "fits" or "deployable" for a
server that could not have started. Each fix below changes what the
Phase 115 entry says; where they disagree, this entry wins.

### llama.cpp is planned with the slots that fit, not the slots asked for

**Decided:** `tight` keeps one meaning for every engine: at least one
full-length sequence fits, but not all of them. What differs is what the
plan does about it. vLLM and SGLang admit sequences as memory allows, so
nothing changes. llama-server allocates the KV cache of every slot at
startup (`ctx_size` is context x slots), so a tight llama.cpp plan now
sets `parallel` to `sequences_at_target` and `ctx_size` to context x that
count. `plan.concurrency` still reports what the workload asked for, and
a warning names both numbers.

**Alternative rejected:** calling a tight llama.cpp plan `no`. A server
with 3 of 8 slots is a working server, and "no" would send the user to a
bigger machine they may not need.

**Not changed:** a q8_0 KV cache is adopted only when it improves the
verdict, not when it would merely fit more slots.

### Tensor parallel follows vLLM's real rule, and replicated KV is paid for

**Decided:** the largest size up to the GPU count where the attention
heads split evenly AND either the KV heads split evenly or there are
fewer KV heads than ranks and the ranks are a whole multiple of them
(each rank then keeps one head, replicated). This replaces "divides both
head counts", which the Phase 115 entry called vLLM's rule and which was
stricter than vLLM: it capped Qwen3-235B (64 heads, 4 KV heads) at 4
GPUs, called 8x H100 a "no", and sent the plan to 8x B200 at more than
twice the price.

**The cost that comes with it:** `kv_copies_under_tp` charges the copies
one replica stores. Fewer KV heads than ranks: `tp / kv_heads` copies.
MLA (DeepSeek, Kimi): `tp` copies, because every rank holds the whole
latent. Before, the latent was costed as if shared out across ranks,
which overstated context and sequences by the TP degree. The budget
reports `kv_copies` and says why in `kv_detail`.

**Not done:** SGLang's `--enable-dp-attention` would avoid the MLA
copies. The plan does not pass it, so the plan pays for them.

### A busy box is sized the way each engine claims memory

**Decided:** `free_vram_gb` is the memory free PER GPU on the busiest
card (the one figure the telemetry row can give). On a box running other
work:
- **vLLM** claims a fraction of each card's TOTAL memory and refuses to
  start when less than that is free. The plan lowers the fraction to
  `floor(0.90 x free / total)` at two decimals and passes it as
  `--gpu-memory-utilization` in `extra_args`, a flag already on the
  vllm-serve allowlist. The 0.90 haircut is kept as headroom for the
  other work growing after the sample.
- **SGLang** keeps `(1 - mem_fraction_static)` of the TOTAL back, so its
  pool is `free - 0.12 x total`, not `0.88 x free`.
- **llama.cpp** has no cap: 0.95 of what is free.

**Why in the compiler:** templates and routes belong to other fix groups,
and the flag already existed. The basis text now names the fraction the
budget really used.

**Verified against:** vLLM main, `request_memory` in
`vllm/v1/worker/utils.py`. Not yet seen on hardware.

### A busy box nobody measured: the figures are absent, and a "no" stays "no"

**Decided:** with other work running and no fresh telemetry, the
arithmetic can only run as if the GPU were empty, which is an upper
bound. So `capacity_gb`, `max_safe_context` and `sequences_at_target` are
null. "Does not fit even empty" stays a definite `no` (before, it was
rewritten to `unknown`, which made the box choosable). Anything better is
`unknown`. A lowered context or a reduced llama.cpp slot count is still
used, and is labelled as what an EMPTY GPU holds.

**Why keep the lowered context at all:** it is the most the box could
ever hold, so asking for more is certain to fail. Withholding it would
plan the full target, which is worse.

### Model names: an active-parameter count is not a size

**Decided:** `parse_model_params_b` skips an active-count token
(`A3B` in Qwen3-30B-A3B) and returns None for the `17B-16E` form
(Llama-4-Scout), where the total is not in the name at all. Read the old
way, a 61 GB model was planned as 6 GB and could be auto-launched onto an
A10. A weight size guessed from a name now also puts a warning on the
plan, because the number picks a machine.

**Not done here:** refusing to auto-launch on a name-only estimate. That
is a guard, and guards live in the routes and orchestrator.

### Quantized checkpoints are checked against each engine's own minimum GPU

**Decided:** a table, `QUANT_MIN_CAPABILITY[engine][quant_method]`,
against the lowest CUDA compute capability of each GPU generation. A
machine below the minimum gets the reason in `blocked`: ranked, never
chosen, even when named. An unrecognised GPU is not blocked and gets a
"not checked" note.

**The review said** fp8 and mxfp4 both need capability 8.0 on vLLM.
Reading vLLM main: `Fp8Config` is 7.5 (a T4 is served, through the Marlin
kernels), `FBGEMMFp8Config` 8.0, `Mxfp4Config` 8.0. SGLang: fp8 8.0,
mxfp4 8.0. So mxfp4 is blocked on T4 and V100; fp8 on vLLM only on V100;
fp8 on SGLang on both. Blocking fp8 on a T4 under vLLM would have been a
false "cannot".

**Keyed by config.json's `quant_method`, not the folded `method`:** the
engines declare minimums per config class, and `fp8` and `fbgemm_fp8`
differ.

**Not covered:** compressed-tensors FP8 repos (vLLM's config-level
minimum is 7.0; its per-scheme checks were not read) and every method not
in the table. Not listed means not checked, not "fine". Read from source,
not yet seen on hardware.

### Smaller truths

- **The plan's `verdict` is the chosen machine's.** With no machine
  chosen it is `no` only when every candidate said no, and null
  otherwise. It used to borrow the top candidate's `fits` for a plan
  with `hardware: null`.
- **"No single machine in the catalog fits"** is said only when the
  catalog was searched. For a named instance or type the warning says
  that machine does not fit and that the rest was not looked at.
- **Online fp8's 0.55x** is a rule of thumb, so it counts against
  confidence: such a plan is at most `medium`. Whether vLLM loads the
  16-bit weights first could not be confirmed for the current image, so
  no fit rule was added for it.
- **A config.json that failed transiently** (429, 5xx, timeout) is cached
  for the 60 s failure TTL, not ten minutes. A 404/401/403 is a settled
  answer and keeps the full TTL.

## 2026-12-10 — Pre-merge fixes, verifier follow-up: the serving compiler

Two verifiers re-read the first compiler fix pass against the engines'
source. This entry adds to the entry above ("Pre-merge fixes: the serving
compiler"); where the two disagree, this one wins.

### SGLang on a busy box gets 0.88 x what is FREE (the first pass was wrong)

**Decided:** on a box running other work, SGLang's pool is `0.88 x free`
on each GPU, the fraction Phase 115 used. This replaces the first pass's
"SGLang keeps `(1 - mem_fraction_static)` of the TOTAL back, so its pool
is `free - 0.12 x total`".

**Why:** SGLang measures the memory that is free BEFORE it loads the
weights (`torch.cuda.mem_get_info`) and keeps `(1 - mem_fraction_static)`
of THAT back. The first pass followed the review's reading (a share of
the card's total) without opening SGLang's source, as it had for vLLM.

**What the wrong rule cost:** nothing unsafe, since the server still
started. But the plan understated the pool by `0.12 x (total - free)` per
GPU and reported false "tight" and "no" verdicts. Qwen3-8B on an H100
with 30 GB free went from "fits" at 32768 tokens to "tight" at 11264,
with a warning that the context was lowered "to fit".

**Verified against:** SGLang main, the KV-pool sizing
(`slack_gb = pre_model_load_memory * (1 - mem_fraction_static)`). Read
from source, not yet seen on hardware.

### A weight size guessed from a model name never buys a machine

**Decided:** when the compiler picked a machine to LAUNCH and the weight
size is a guess from the model name, the plan keeps that machine as a
suggestion but is `deployable: false`, with a warning that says why.
`/models/deploy` already refuses a plan that is not deployable, so
`auto_launch` answers 409 and nothing is launched or queued. Still
deployable:
- a connected instance (nothing new is paid for);
- a machine the caller names with `instance_type` (their decision, the
  same rule an "unknown" verdict follows).

**Why:** the name parser now reads every real MoE name tried, but it
cannot read every name (`qwen3-30ba3b` is still taken for 3B). Each
misread has the original consequence: a 61 GB model planned as 6 GB and a
24 GB A10 launched and paid for. A warning does not stop an agent that
passes `auto_launch=true`.

**Why in the compiler:** `deployable` is the compiler's field and the
deploy route already obeys it. No route changed, and the rule exists once.

**Alternative rejected:** more regexes. Each one closes the names it was
written for and no others.

**The cost:** every `/data/models/...` path is a name guess, because the
disk is not readable before a box is up. Serving a merged model on a NEW
machine (the last step of the distill loop) now needs `instance_type`, or
a connected instance. This supersedes "Not done here: refusing to
auto-launch on a name-only estimate" in the entry above.

### Quantized checkpoints: packaging formats are keyed by scheme, and "not listed" is said

**Decided:** two changes to `QUANT_MIN_CAPABILITY`.
- compressed-tensors (llm-compressor's `-FP8-dynamic` repos) and modelopt
  (NVIDIA) each carry several schemes under one `quant_method`, so they
  are keyed `quant_method/scheme`, the scheme being the name
  `normalize_quantization` folds the config to. On vLLM:
  `compressed-tensors/fp8` needs 7.5 (below 8.9 vLLM loads the
  weights-only W8A16 scheme, whose minimum is 7.5), so a V100 is refused
  and a T4 is not; `modelopt/fp8` needs 8.0, so a T4 and a V100 are both
  refused.
- a quantized checkpoint whose method has NO entry for the engine gets a
  "was not checked" note on every candidate, and a warning on the plan
  for the chosen machine. It is still not blocked.

**Why:** the first pass keyed the table on three raw `quant_method`
strings and returned nothing for the rest, so an FP8 checkpoint in
compressed-tensors packaging was planned as deployable on a V100, with no
block and no note. Not listed read as passed. This supersedes "Not
covered: compressed-tensors FP8 repos" in the entry above.

**Not checked at all:** llama.cpp (it serves GGUF files and does not read
`quantization_config`). Read from vLLM main, not yet seen on hardware.

### Free memory larger than the card means the inputs disagree

**Decided:** when `free_vram_gb` is larger than `vram_per_gpu_gb`, the
budget sizes nothing: the verdict is "unknown" and the basis names both
figures. The first pass cut the free figure down to the card size.

**Why:** the cut made a busy box look idle. The plan route divided a
per-card telemetry total by the GPU count, so an 8x H100 box with 22.6 GB
free on an 85.5 GB card arrived as "22.6 GB free of 10.7 GB". Clamped, it
read as an empty 10.7 GB card: vLLM got no `--gpu-memory-utilization`,
and 10.69 was reported as measured.

**Limit:** this catches the disagreement only when it is visible. A wrong
total that is still above the free figure looks like a valid input. The
real fix is the route passing the per-card total, undivided (routes
group).

### `kv_copies` is null when the head counts are unknown

**Decided:** with more than one tensor-parallel rank and no KV-head count
(config.json was not read), `memory.kv_copies` is null. The cache is
counted once, and `kv_detail` and a memory note both say so. It was 1.0.

**Why:** the real figure could be 2 or more (it is 2 for Qwen3-235B on 8
GPUs), and 1.0 in the payload reads as a fact.

**Alternative rejected:** turning the verdict into "unknown". The KV
figure in this case is already a labelled heuristic, and it already
lowers the plan's confidence.

## 2026-12-10 — Pre-merge fix pass (Phases 113b-115): dispatcher group

An independent review of the three stacked phases confirmed the defects
below before the merge. Each entry is a choice with a real alternative;
the regression tests are in `backend/tests/test_premerge_dispatcher.py`.

### A scratch task is re-adopted without a launch row; the cloud sweep is the witness that an adopted box is gone

**Decided:** `_readopt_one` fails a task unpolled only when its files were
on a filesystem nobody can name any more (`not scratch and not
filesystem`). A scratch-mode task (`storage_mode` `ephemeral_cache` or
`scratch`) keeps its log and exit file on the box's own disk, so it is
polled there whether or not the box has a launch row. That is the adopted
box: no row, and since Phase 114 able to run a scratch-capable server,
which every `--reload` used to mark failed while the container kept
running and billing.

An adopted box has no row to flip to `terminated`, so the poller asks
`Orchestrator.instance_known_gone()`. It is true only on evidence: a sweep
has run, the id was not in it, and `_may_conclude` allows the conclusion
(every provider answered or is unreadable). "No sweep yet" and "a provider
did not answer" are false, and the poller keeps waiting.

**Alternative:** give adopted boxes a synthetic launch row. Rejected: a
row means "Manifold launched this and knows its cost and filesystem", and
several guards read it that way.

**Also:** the connection-lost hand-off re-reads the task
(`queue.get`) instead of passing the dict the pick read while the task was
queued. That dict has no `instance_id` and no `storage_mode`, so the
hand-off failed every task unpolled, on every kind of box. And
`asyncssh.DisconnectError` is caught beside the builtin `ConnectionError`:
`asyncssh.ConnectionLost` is not a `ConnectionError`, so a real mid-stream
drop never reached the hand-off.

### A cache a template declared is the one flagged thing a termination may leave behind

**Decided:** the rescue sets aside flagged files inside a directory that a
template declared a re-downloadable cache AND that landed on scratch
because the box has no filesystem. They are not downloaded and not counted
as `unsaved`. They are reported: `cache_not_saved` in the rescue report, a
clause in `summarize()`, and a `data_rescue` audit row even when nothing
else was found.

The exemption is built to be hard to widen, because the other side of it
is deleted with the instance:
- `data_safety.split_declared_cache` accepts only a directory strictly
  inside `/workspace/ephemeral/cache`. `outputs/`, scratch as a whole, the
  cache root itself and anything that normalizes out of `cache/` exempt
  nothing.
- A file matches on whole path components of its confined path
  (`cache/hf-old` is not inside `cache/hf`).
- The dispatcher names the directories: only tasks recorded on that
  instance with `storage_mode == "ephemeral_cache"`, only their
  `fallback_ephemeral` mounts (which the loader allows under
  `{persistent}/cache/` and nowhere else), and never a mount whose path
  takes a `{{parameter}}`.
- A bare Orchestrator, or any error while asking, treats every flagged
  file as data. The cost of that direction is a termination that stops and
  asks.

**Why:** with no filesystem there is nothing to sync 40 GB of weights to,
so every idle sweep and ceiling on the default no-filesystem deploy path
was refused forever. Phase 90's "an abandoned server bills until a human
notices" was back.

**Alternatives:** (1) teach the sidecar to skip `cache/`. Rejected: the
sidecar is embedded in cloud-init, so running boxes would keep the old
behaviour, and it would hide the files from the unpersisted view, where
they are a true answer. (2) `force=True` from the idle sweep for scratch
serving boxes. Rejected outright: no unattended loop may issue the burn.
(3) exempt by filename pattern under any `cache/` directory. Rejected: an
output written to a directory that happens to be called cache would be
lost; only a template's own declaration counts.

### A queued task bound to an instance holds its port

**Decided:** `serving.occupied_ports` counts three holders: running
template servers, registered endpoints, and queued manual tasks bound to
that instance (`target_instance_id`, or a launch-bound deploy once its
launch has an instance). The deploy port pick and the enqueue-time 409
both read it, so two deploys a moment apart get two ports, and a targeted
task on a promised port is refused with the queued task's id. The
dispatcher's last check before `docker run` passes `include_queued=False`:
the task it is dispatching is itself still `queued` there, and the pick
already decided who goes first.

**Alternative:** a port-reservation table written at enqueue. Rejected as
a second source of truth for something the task row already says.

**Known gap:** a deploy that carries an explicit `plan` awaits model
metadata between its collision check and the enqueue, so two truly
parallel calls can still both pass. Without `plan` there is no await in
between and the second caller gets the 409.

### A picked task holds its slot before it is marked running

**Decided:** the dispatcher records the instance each in-flight pick was
made for (`_dispatching_on`), and `_pick_dispatchable` holds those slots
before it picks anything. `_busy_map` is built from RUNNING tasks, and a
picked task stays `queued` through its image preflight, so on a cold image
cache the next one-second tick dispatched a second batch job onto the same
GPU or a second server onto the same port. `_settle_launch_bound` skips a
task that is mid-dispatch for the same reason: it used to fail a task that
then ran anyway.

**Why in the pick and not in `_busy_map`:** the reservation then lives
exactly as long as the task is both `queued` in the database and in
`_dispatching`. It cannot outlive what already prevents a re-pick.

### Capacity is something a provider claims; "sold here" is not "in stock here"

**Decided:** `CloudInstanceTypeSpec.reports_capacity` (default `False`).
Lambda sets it: its catalog field is `regions_with_capacity_available`.
GCP does not: its list is the zones an accelerator exists in.
`regions_with_capacity` is `None` for a cloud that does not report, and
`capacity_in(region)` answers `True`/`False` only for one that does. `None`
is "unknown", never "nowhere".

What follows from it:
- `_capacity_status` returns unknown for GCP, so a GCP auto-managed job is
  never parked on "not in the offered-zone list". It goes to the guarded
  launch path, which launches it or refuses with the real reason. A launch
  the cloud itself turned away for capacity still parks the job
  (`_capacity_denied`): that is evidence.
- A GCP capacity watch no longer fires. Before, it matched on its first
  poll: status `available`, a `capacity_available` audit row, an
  "available" notification, and with auto-launch on, a launch, after which
  it stopped watching. Now it stays `watching`, `last_checked` stays unset
  (nothing was checked), and the owner is told once
  (`capacity_watch_unanswerable` audit row, one notification) that the
  catalog has nothing to match.
- Autopilot's `list_instance_types` gives such a cloud `regions_offered`
  and `capacity: "unknown"` in place of `regions_with_capacity`.
- `_capacity_hint` says nothing about a cloud that does not report.

**Alternatives:** (1) keep the GCP watch firing and reword it "offered".
Rejected: a watch exists to wait out a stockout, and one that fires at
once and auto-launches into the stockout is worse than none. (2) refuse a
GCP watch at `POST /watches`. Better still, and left as a follow-up: it is
a route change. (3) default `reports_capacity` to `True`. Rejected: a
provider must claim capacity knowledge by saying so, so a new cloud cannot
inherit the claim by omission.

**Supersedes** the Phase 114 test `test_a_capacity_watch_can_watch_gcp`,
which asserted the immediate `available`.

### Not probed yet is null in every agent field, `agent_ready` included

**Decided:** `AGENT_PROBE_PENDING` (all null) is what a reader sees while
no probe has finished: `waiting_for_ready`, `running`, `not_started`.
`AGENT_PROBE_DEFAULTS` (`agent_ready: false`) is now only the starting
point of a probe that actually ran, so "probed, got no answer" stays
false. The Phase 115 entry already said "not yet tested is `null`, never
`false`"; the code returned false.

### "Loaded and answering" names only the endpoints that answered

**Decided:** the idle sweep's probe returns two lists, loading and
answering. A registration past its loading grace whose server does not
answer is in neither. The `serving` verdict is built from `answering`
only; with nothing answering, the box is judged by telemetry like any
quiet box (`gpu_busy` / `idle_countdown`), and every verdict names the
silent registration: "registered endpoint 'x' (port N) is not answering".

**Why not drop the dead registration:** the user made it, and a server
that is restarting would lose its route. It is reported, not removed.

### A registration change forgets what was known about the port

**Decided:** registering (an upsert) or deregistering a port calls
`Dispatcher.endpoint_registration_changed`, which drops the readiness
cache entry and the agent verdict for `ep:<instance>:<port>` and cancels a
probe in flight. Both describe a process, and re-registering a port is how
a user says a different server answers there now.

**Why not rely on "the verdict is dropped when the server stops
answering":** nobody polls a deregistered port, so that moment is never
observed, and a swap inside the 30 s ready TTL is not seen either. Server B
was reported with server A's `agent_ready: true` and was never probed.

**Known gap:** a status call already awaiting its probe when the
registration changes can still write the old readiness back. The result is
a false negative for the new server, never a false positive.

### An endpoint is named by what its server answers to

**Decided:** `serving.task_model_id` returns, in the order the servers
resolve it:
1. `--served-model-name` in `extra_args` (it comes last on the command
   line; tokenized with shlex, like the validator and the bootstraps);
2. the `served_model_name` parameter;
3. llamacpp-serve's `alias`;
4. what the task loads: `model_id`, or llama.cpp's `model`;
5. the template name.

`ServingEndpoint.source_model` keeps what the task was told to LOAD, and
`find_endpoint` matches the answered-to name first, then `source_model`.
Asking for a model's status by the id it was deployed with finds the
server either way.

**Why:** with `served_model_name` set, vLLM answers only to that name and
returns 404 for the HuggingFace id. Chat, the OpenAI proxy, Autopilot and
subagents all forced the registry's name into the request, so every
Manifold route failed against a server whose `agent_ready` read true.
llama.cpp has no `model_id` parameter, so every llama.cpp endpoint was
called "llamacpp-serve" and the status-by-model call said `serving: false`
while it served.

**Interim:** the name is derived from what the task asked the server to
do. The next phase reads `served_ids` from the server's own `/v1/models`,
which also covers LoRA names and multi-name servers. Not verified against
a running vLLM: mocks only.

### A bare GGUF repo finds the server that loaded one of its quants

**Decided:** `serving.find_endpoint` has a third and last match, after the
name an endpoint answers to and its `source_model`: the repo part of a
llama.cpp reference (`hf_lookup.split_model_ref`). Asking about
"owner/repo-GGUF" finds the server that loaded "owner/repo-GGUF:Q4_K_M".

**Why:** `/models/deploy` with a bare GGUF repo lets the compiler pick the
quant, so the task's `model` is "repo:QUANT" while the caller, and the
plan's `model_id`, only ever named the repo. The status call by the id
that was deployed said `serving: false` while the server ran.

**Narrow on purpose:** it only widens a question that named no quant.
"repo:Q8_0" does not find the Q4_K_M server (different weights), another
repo does not, and the reply's `model_id` is the full reference that is
really loaded, so the caller sees which quant it got. Two quants of one
repo on one box: the bare repo gets the first to come up, like any
unfiltered question, and `endpoints` lists both.

**Alternative:** name the endpoint by the bare repo. Rejected: two quants
would share one name and the registry would hide which weights are loaded.

### A scratch cache is declared against the instance, not read off a task row

**Decided:** a `scratch_caches` table (`instance_id`, `path`, the first
`task_id` that declared it, `declared_at`) holds the cache directories a
termination may leave behind. The dispatcher writes it at the moment it
marks a task running in `storage_mode == "ephemeral_cache"`
(`_declare_scratch_caches`), before the container can download anything.
`Dispatcher.declared_cache_dirs` reads that table and nothing else.

The rows live as long as the box and no longer:
- `Orchestrator.terminate` drops them after the instance is destroyed;
- the launch reconcile drops them when an active row's instance has
  vanished from its provider's list;
- the connection reaper drops them when it reaps a connection, which is
  the only witness for an adopted box (no launch row for the reconcile to
  act on). A sweep that may not conclude the box is gone (`_may_conclude`)
  forgets nothing.

Re-adopting a running scratch server restates its declaration once the box
has answered, so a server dispatched before the table existed is covered.

**Why:** the first version of this fix worked the directories out from the
task rows on the instance. Job history is the user's to clear
(`DELETE /tasks/finished`, `DELETE /tasks/{id}`), so "stop the server,
clear finished jobs, walk away" deleted the only record. The weights
counted as unsaved data again, there was no filesystem to save them to,
and the idle sweep and the ceiling were refused forever: the original
defect, reached another way. It failed in the safe direction (it blocked,
it did not delete), but the box billed until a human noticed.

**Why forget at all:** a leftover row is the unsafe direction. An instance
id can come back (a GCP instance is known by its name), and a declaration
from the old box would exempt files on a new one that declared nothing.

**Alternatives:** (1) refuse to delete a finished task while its instance
is alive. Rejected: it makes job history hostage to the box, and it is a
route change for a dispatcher fact. (2) keep the declaration on the launch
row. Rejected: an adopted box has none, and it can run a scratch server
since Phase 114. (3) treat any `cache/` directory on a box with no
filesystem as a cache. Rejected for the same reason as before: only a
template's own declaration counts.

**Known gaps:** an adopted box terminated outside Manifold while the
backend was not running, or after its connection was already gone, keeps
its rows, because nothing observes it go. And a box whose stopped
server's task row was cleared before this change has no declaration and
is still refused; `ephemeral_cache` is new in these phases, so only a
database written by the unmerged branch can be in that state.

**Supersedes** the bullet in "A cache a template declared is the one
flagged thing a termination may leave behind" that said the dispatcher
names the directories from the tasks recorded on the instance.

**Touches** `db.py` (one new table, three methods, nothing existing
changed).

### A watch that cannot be answered is `unanswerable`, not `watching`

**Decided:** when the watch checker meets a watch on a cloud whose catalog
does not report capacity, it writes status `unanswerable` on the watch row
(`_mark_watch_unanswerable`), records one `capacity_watch_unanswerable`
audit row and sends one notification. `last_checked` and `triggered_at`
stay unset: nothing was checked and nothing was found.
`db.active_watches()` selects `watching` only, so the row is examined
once; the in-memory set that used to de-duplicate the audit row per
process is gone. `DELETE /watches/{id}` still cancels it.

**Why:** the first version of the capacity fix stopped the watch from
firing but left it `watching`, re-read and skipped on every poll. The only
signals were an audit row and a notification the user can switch off, so
`GET /watches` showed a live watch that the checker had already decided
could never fire. "We cannot tell" is a state of its own; the row has to
carry it, and the notification only announces it.

**Alternatives:** (1) refuse the watch at `POST /watches`. Still the
better front door and still a follow-up (a route change); the state is
needed regardless, for rows that already exist. (2) set it to `cancelled`.
Rejected: the user did not cancel it, and the reason would be lost.
(3) a notification kind of its own instead of `capacity_available`.
Left: it needs a preference toggle, a config default and dashboard
labels; the "Job parked" notice already shares the kind.

**Supersedes** the sentence in "Capacity is something a provider claims"
that said the watch stays `watching`. A Lambda watch for a region with no
capacity is a real watch and stays `watching`.

**Also pinned now:** the `None` branch in `Orchestrator._capacity_hint`
(a GCP launch that runs out of capacity attempts fails with "Try again
later ..." and claims nothing about where the type is in stock) and
Autopilot's `regions_offered` + `capacity: "unknown"`. Both behaved
correctly but had no test; reverting either hunk passed the suite.

## 2026-12-10 — Pre-merge fix pass (phases 113b-115): the templates group

### A caller's value never becomes an engine flag

**Decided:** A template that declares an `arg_allowlist` on any parameter
has said where flags come from. Every other string parameter of that
template is then a VALUE, and no whitespace- or comma-separated piece of it
may start with `-` (`templates.parameter_value_problems`, called from
`coerce_parameters`, so enqueue and the dispatcher's re-check both refuse
it). The vllm-serve and sglang-serve bootstraps refuse the same thing again
before exec, and glue every `extra_args` value to the flag before it
(`--max-num-seqs 8` reaches the engine as `--max-num-seqs=8`). vllm-cluster
has no allowlist, so only its script refuses a `model_id` starting with `-`.

**Why:** the review found two ways to reach `--trust-remote-code` without
`allow_remote_code`, past the allowlist and the Phase 115 policy gate:
- sglang-serve split `lora_paths` into separate arguments after
  `--lora-paths`, so a piece starting with `-` was a real flag;
- vllm-serve put `model_id` in the positional slot, and the validator
  accepts one bare value after ANY allowlisted flag, so
  `model_id="--trust-remote-code"` plus
  `extra_args="--enforce-eager attacker/repo"` served the attacker's repo.

**Alternatives:**
- Teach `_validate_arg_string` which allowlisted flags take no value: a
  second list to keep in step with two engines' CLIs. Gluing needs no list.
  The cost is that `--enforce-eager some/value` now fails at engine startup
  (argparse refuses a value on a no-value flag), not at enqueue.
- Widen `guard_remote_code` to scan every value for the flag: it would
  catch this flag and miss the next one (`--model-path`).

**Not verified:** checked against argparse shaped like both CLIs, not
against a running vLLM or SGLang.

**Still open:** lora-merge and llm-eval load with `trust_remote_code=True`
and declare no `allow_remote_code`, so "the guard covers every bundled
path" (Phase 115) is not true for those two. Unchanged since phase 84;
follow-up, needs a hardware run.

### `{{param}}` is substituted once, and the mount jail is checked on the final path

**Decided:** `templates.substitute_parameters` replaces every `{{name}}` in
one regex pass over the template's own text. The docker command, mount
paths, output paths and the preview all use it. Mounts are checked three
times with one rule (`templates.mount_escape`: no `..` component, and the
path is the root or under `root/`):
1. at template load, on the template's text;
2. at enqueue, on each mount with its parameters filled in;
3. in `render_docker_command`, on the path docker is given, which raises
   rather than emit a command.

**Why:** the old loop replaced one parameter at a time over text that
already held earlier values. A value containing another parameter's
`{{name}}` got that parameter pasted inside its own quotes, the quoting
cancelled, and `$(...)` ran on the instance host. Separately, the jail was
a string-prefix test on the template text only, so `input_dir="../../.."`
mounted the instance's root, and `/workspace/ephemeral2` or
`{persistent}/../x` loaded as legal mounts.

**Alternatives:** refusing `{{` in values would also work for the first
bug, but it leaves the renderer's promise ("every value is quoted")
depending on a check somewhere else.

**Behaviour change:** a custom template whose mount text contains `..`, or
is a sibling of an allowed root, no longer loads.

### Only bundled templates may ask for HF_TOKEN

**Decided:** `parse_template(..., custom=True)` and
`load_templates(dir, custom=True)` refuse a custom template that declares
`secret_env`. The custom-templates directory and every save path (Jobs
page, MCP `save_template`, Autopilot) pass `custom=True`. The check is on
who wrote the text, never on the name, so a custom template that shadows
`vllm-serve` inherits nothing. This amends the Phase 114 entry "HF_TOKEN
reaches a container through a 0600 env-file".

**Why:** the allowlist limited WHICH secret, not WHOSE code receives it.
Saving a template takes the operator role, or an Autopilot action with no
approval gate, and `command: sh -c 'echo $HF_TOKEN'` printed the owner's
token into a job log any viewer can read.

**Alternatives:**
- Gate by role in auth.py (admin may author `secret_env`): templates are
  files, and a file dropped in the directory has no author to check.
- A per-template approval: more surface than one refused key deserves.

**Cost:** an owner's own custom template can no longer receive the token;
gated models are served through the bundled serve templates.
`docs/custom-templates.md` still documents `secret_env` for custom
templates and must be corrected.

**Known gap:** a run capsule frozen before this change from a custom
`secret_env` template still replays with the token, because a capsule does
not record whether its template was custom. Only a database that ran the
unmerged branch can hold one.

### Smaller fixes

- **Ports:** `effective_parameters` reads integer parameters with the same
  `int()` as `coerce_parameters`. Task rows keep what the caller sent, so a
  stricter reader (`"+9000"`, `9000.0`, `"9_000"`) lost sight of a running
  server: no chat, no port-collision check, no still-loading shield from
  the idle sweep.
- **Presets pin their context; the 32768 default stays.** Qwen3-8B (A10),
  Qwen3-14B and Qwen3.6-27B-FP8 (A100 40 GB) carry `max_context: 8192`,
  which is what the same click served before Phase 115. The compiler's
  arithmetic puts Qwen3-8B on an A10 at about 18k tokens. The other two are
  estimated from weight sizes, with no fixture. None of it is measured on
  hardware.
- **SGLang LoRA with nothing preloaded** passes `--lora-target-modules all`
  beside `--max-lora-rank`. SGLang refuses to start without both when
  `--lora-paths` is empty, and the compiler routes swarm+LoRA plans there.
  From memory of SGLang's `server_args.py`; not verified on hardware.
- **ray-cluster `num_gpus` defaults to 0** (flag omitted, Ray detects).
  The old default of 8 overrode detection on every box.

## 2026-12-10 — Pre-merge fix pass, templates group: verifier follow-up

Three decisions from the second pass over the templates fixes. The first
one replaces a decision the first pass made.

### Saving a template that asks for HF_TOKEN takes the admin role

**Decided:** `parse_template` takes `author_role`, the role of whoever is
saving the text. A template that declares `secret_env` is saved only when
that role is `admin` (`SECRET_ENV_AUTHOR_ROLE`). The Jobs page and the MCP
tool pass the request's role, so the owner token, a minted admin, and the
one user of open mode (no API token configured) can save one. An operator
gets a 422 that names the rule. Autopilot's save path passes
`AUTOPILOT_AUTHOR`, which is not a role, so a brain is refused whoever
started the run. `author_role=None` means nobody is saving: bundled files,
files already in the custom-templates directory, and specs frozen in run
capsules are loaded without the check.

This replaces the first fix pass's rule that a custom template may never
declare `secret_env`. That rule closed the hole and also took the documented
Phase 114 feature away from the owner: no batch job (a gated download, a
fine-tune on a gated base) could receive the token.

**Alternatives:**
- Keep the blanket refusal: safe, and it removes the feature for the one
  person it was built for.
- Check the role in auth.py by raising `POST /templates/custom` to admin:
  operators save ordinary templates every day; only the secret is the
  admin's.
- Check the role of whoever RUNS the job at dispatch: the operator's own
  command would still be the one that receives an admin's token whenever an
  admin ran it.
- Let Autopilot save one behind an approval gate: `save_template` is not a
  gateable action today, and adding one is a change to agent.py and the
  Settings page, not to the template loader.

**What it does not cover:** files are trusted at load. A token-asking file
in the custom-templates directory was saved by an admin or written by
someone with access to the data directory, where `.env` also lives. An
operator can still RUN an admin's token-asking template with their own
parameter values; the admin who wrote its command is answerable for what it
does with them.

### A placeholder inside a quoted string takes plain values only

**Decided:** `templates.quoted_placeholders` walks a template's command the
way the instance's shell reads it and names every `{{parameter}}` that sits
inside `'...'` or `"..."`. In those positions `coerce_parameters` accepts
only a value that needs no shell quoting (letters, digits and
`_ @ % + = : , . / -`), and `render_docker_command` refuses again on its
own. gpu-smoke and nanogpt-pretrain, the two bundled templates written that
way, now pass their parameters as arguments (`bash -c '... "$1"' manifold
{{note}}`), so any text is accepted there.

Shell-quoting a value only works where the shell is not already inside a
string. In `bash -c "echo {{note}}"` the value's quotes are plain
characters and the instance's shell runs a `$(...)` in the value, outside
the container, with the secret env-file and `docker inspect` in reach.

**Alternatives:**
- Refuse such a template at load: correct, and it would stop the owner's
  two existing custom templates (and most agent-written ones) from loading.
  The value rule keeps them working for every value that ever worked in
  them; a value needing quotes arrived broken there even when honest.
- Quote differently per context (escape for double quotes): the inner
  `bash -c` re-reads the string, so no single escaping is right for both
  shells.
- Fix only the two bundled templates: the same shape is what people and
  agents write first.

**What it does not cover:** the walk follows `'`, `"` and backslashes. It
does not follow `$(...)` or here-documents, and it cannot judge what a
template's own script does with an argument (`eval "$1"` is the author's
choice). Numbers and booleans are plain by construction, so the documented
`--resolution {{resolution}}` inside quotes is unchanged.

### A model_id never starts with "-", in any template

**Decided:** `parameter_value_problems` refuses a `model_id` that starts
with `-` in every template, bundled or custom. The first pass refused flags
in plain values only for templates that declare an `arg_allowlist`.
vllm-cluster declares none and still puts `model_id` in vLLM's positional
slot, so `--trust-remote-code` was accepted, queued, could boot a multi-GPU
box through auto-manage, and was refused only by the script on the
instance. The script's own check stays as the last line of defence.

**Alternatives:**
- A new template field (`values_only: true`): run capsules freeze a
  template field by field, so a field the freezer does not know is dropped
  on replay.
- Bind the full "no part may start with -" rule to every template:
  script-run's `args` exists to carry flags.
- Give vllm-cluster an `extra_args` allowlist so the existing rule binds
  it: a new passthrough on an engine script nobody can run without
  hardware.

The rule keys on the parameter NAME, as `guard_remote_code` already does
for `allow_remote_code` and `model_id`. A HuggingFace repo id cannot start
with `-` (huggingface_hub's own validator, from memory: the library is not
installed here to check), and a local path starts with `/`.

## 2026-12-10 — Pre-merge fix pass: dashboard

### The auto-manage, watch and workspace forms are Lambda forms, and say so

**Decided:** The Jobs page's auto-manage controls, the capacity-watch panel,
the GPU-workspace launch form and the Storage page's "create filesystem"
form read Lambda's catalog BY NAME (`/instance-types?provider=lambda`,
`/regions?provider=lambda`) and name Lambda again on submit (`POST /tasks`
with auto_manage, `POST /watches`, `POST /clusters/launch`). One constant,
`LAMBDA_PROVIDER` in `dashboard/lib/api.ts`, feeds both halves. A one-line
note under each form (`LambdaOnlyNote`) says which cloud it works with, and
says it explicitly when the account default is another cloud.

`provider` is now a REQUIRED argument on `api.instanceTypes`, `api.regions`,
`api.estimate` and `api.modelFit`, and a required field on the auto-manage
config, the watch body and the workspace launch request. Leaving it out is a
build error.

**Why:** The backend answers an omitted provider two different ways. The
catalog routes fall back to Lambda; the submit routes fall back to the
account default (Phase 114). A form that omitted it on both sides offered a
GCP-default account Lambda's list and then had every option refused as
"Unknown gcp instance type". The required argument is what stops the next
form from drifting the same way: the Storage page had the same provider-less
read and was only found because the build refused it.

**Alternatives:** Make the forms follow the account default. Rejected for
this pass: their storage step is a Lambda filesystem (`/filesystems` answers
for Lambda alone; GCP uses volumes with zone rules), so "following the
default" means a second form, not a parameter. Until that exists, a GCP
watch, auto-managed job or workspace is created through the API or MCP with
an explicit `provider`.

### A Jobs card asks about its own server, and the chip follows the template's role

**Decided:** `GET /instances/{id}/model` describes ONE endpoint per request
(the first, unless a port is named). A serve card now finds its own task in
that route's `endpoints` list and asks again with `?port=`. Only an answer
that names the card's task is used. When the backend answered and the task
is not an endpoint, the card renders no chip.

Which cards get a chip is no longer a list of template names. It is the
template's declared `role: server` plus at least one published port (both
already on `GET /templates`). The "Run after" picker hides parents by the
same `role`, which is what the backend's 422 keys on. The model name on the
chip and the terminal button comes from the status response, not from the
job's `model_id` parameter.

**Why:** Two servers on one box is the Phase 114 headline, and the second
card showed "model loading" for as long as the first server ran: a false
statement about a server that was answering. The name list went stale the
day llamacpp-serve shipped (no chip, and offered as a parent that could only
be refused). The name must come from the backend because a served alias, or
llamacpp-serve (which has no `model_id` parameter), is routed under a name
the job's parameters do not contain.

**Why no chip rather than "loading":** "Loading" for a task the backend is
not probing is a claim with nothing behind it. ray-cluster is a server with
no port; it gets no chip.

### Chat names the endpoint it is showing

**Decided:** The chat panel's POST always carries the `port` of the model in
its header. When an instance has more than one endpoint the panel shows a
Model picker, above the loading state as well as the chat. If the picked
server stops, the panel falls back to the backend's default endpoint.

**Why:** Unnamed, a message goes to whichever endpoint is first by the time
the request lands, which need not be the one on screen. And a template
server that is still loading sorts ahead of a ready registered endpoint, so
without a picker the ready model could not be reached from the dashboard at
all.

### Response-only and optional fields the dashboard now reads

- **`cross_provider_warning`** (launch and workspace-launch responses only):
  both forms keep the response and show the warning after the launch is
  admitted. Absent means every cloud answered and nothing is printed.
- **Run capsules:** `task_present` on the detail view and
  `result_integrity_verified` on list rows are typed optional. No result and
  `task_present === false` reads "removed", never "pending". The result's
  hash check is shown only when it is a boolean: null (no result yet) and
  absent (not reported) print nothing, never a pass.
- **Workspace burn rate:** a workspace whose type is not in the catalog the
  panel holds prints "rate unavailable". It used to print `$0.00/hr` on a
  machine that was billing.

## 2026-12-10 — Pre-merge fix pass, second round: capsule list cost, MCP deploy parity, capacity that nobody observed

Second and last fix round on `phase-115-model-compiler` before the merge.
Tests: `backend/tests/test_premerge_bridge.py`.

### The capsule list reads a summary, and result integrity lives on the detail view

**Decided:** `GET /run-capsules` reads a new append-only table,
`run_capsule_result_summaries` (recorded_at, status, runtime_seconds,
actual_cost_cents), and never opens `run_capsule_results`. The summary is
inserted in the same transaction as the result. A list row carries no
`result_integrity_verified` at all: the field is absent, not null.
`GET /run-capsules/{id}` keeps `result_integrity_verified` and gains
`summary_matches_result` (true / false, null while there is no result).

**Why:** the Jobs page polls the list every 5 s. `result_json` embeds the
run's whole log, and the list selected, parsed and (after the first fix
round) hashed it for every row: 163 ms for ten 20,000-line runs, seconds
for a hundred, all on the event loop that also runs the dispatcher and the
`/v1` proxy, and nothing the user could clear. Measured after: 1.3 ms for
the same ten runs.

**Why the list gives up the result verdict:** checking a result against
its hash means reading every byte of it. There is no cheap version, and a
cached verdict would be a stale one, which is worse than none. So the
verdict is given where the record is read anyway, one capsule at a time.
This reverses the first round's data-integrity#5 answer.

**The cost, stated:** the summary is outside `result_sha256`. Someone who
edits the summary row changes what the list shows. The detail view compares
the summary with the verified record and says so
(`summary_matches_result: false`, and a red line in the capsule panel).

**Alternative:** two new columns on `run_capsule_results`. Rejected for two
reasons. Columns added by `ALTER TABLE` sit after `result_json` in the row,
so SQLite still walks the log's overflow pages to reach them. And old rows
would need an `UPDATE` on a table whose rule is "no UPDATE path"; a second
table is filled with INSERTs only.

**Alternative:** `json_extract` in the list query. Rejected: it still
parses every log on every poll, only in C.

**Older databases:** a result written before the table existed has no
summary. Every open checks for those (ids only) and writes them, parsing a
result only when its summary is missing. An unreadable old result gets the
row's own status column and NULL runtime and cost. Checked on every open,
not once, because an older build can still be pointed at the same file.
**Risk:** a result written by an older build while this one is running is
listed without its result until the next start.

### An agent can get a long run's capsule without its whole log

**Decided:** `GET /run-capsules/{id}?log_tail=N` returns the last N log
lines and `logs_omitted`. The integrity flags are computed on the whole
record first, and `result.log_line_count` and `result.logs_sha256` still
describe the whole log. Without the parameter the route returns every line,
as before. The MCP tool `get_run_capsule` defaults to `log_tail=200`;
`log_tail=null` or `export_run_capsule` gives the full log.

**Why:** with the result verdict moved off the list, `get_run_capsule` is
where an agent goes for it, and 500 log lines is already about 100 KB in
one tool result.

**Risk:** the MCP tool's default changed from "every line" to "the last
200, and it says how many it left out".

### deploy_model takes every choice plan_model_deployment takes

**Decided:** the MCP tools `plan_model_deployment` and `deploy_model` both
accept `engine_preference`, `quant_preference`, `prefix_caching` and
`max_num_seqs`, and `deploy_model` also `max_lifetime_seconds` and
`idle_timeout_seconds`. The bridge passes them through and decides nothing.
It leaves out only what was not given: `None`, or `""` for text. A `0` or
an empty plan is sent, so the backend's refusal reaches the agent.

**Why:** the plan tool's docstring said "pass the plan (or the same
arguments)", and the same arguments could not be passed. Through the MCP
dispatch an unknown argument is dropped without an error, so an agent that
planned sglang with fp8 got a queued vllm-serve and a 202. The truthy
filter also dropped `max_active_seconds=0`, which turned the backend's 400
into a launch with no bound.

**Not changed:** a supplied plan that names a connected box is still
refused with `auto_launch` (409). The way to put a planned model on a new
GPU is the planning arguments, and the 409 now says so.

**Worth knowing:** a plan is compiled for one machine. fp8 is applied only
on GPU generations that support it, so the same arguments give a different
`extra_args` on an A100 than on an H100. The docstring says to name the
same `instance_type`.

### A bridge call that timed out is not "the app is not running"

**Decided:** `_call` answers a read or write timeout with its own message:
the request may have landed, look for it before repeating anything that
launches, deploys, queues or terminates. The result carries
`timed_out: true` and keeps `unreachable: true`. A refused connection or a
connect timeout, where nothing was sent, keeps the old text.

**Why:** the old text told the agent to relaunch Manifold and try again,
which is the retry that buys a second GPU when the account allows two.

**Not done:** an idempotency key on launches. Until there is one, the
message is the only thing between a timeout and a double launch on an
account whose concurrency limit is above 1.

### "Offered here" is never published as "has capacity"

**Decided:** for a cloud whose catalog does not report live capacity
(`reports_capacity` false, GCP today):
- `/instance-types`: `regions_with_capacity` is null, and the zones go out
  as `regions_offered`;
- `/gpu-guide`: `regions_with_capacity` null, `available_now` null,
  `regions_offered` present;
- `/launch-options`: every target carries `capacity: "unknown"`, and the
  response a `capacity_note`;
- `POST /watches`: refused with 400 and the reason.
Lambda's payloads are unchanged on all of them.

**Why:** the first round removed this mislabel from the dispatcher, the
watch checker and Autopilot. These routes still told the launch form and
every agent that a GCP zone had a machine nobody had checked, and still
accepted a watch that could only end as `unanswerable`.

**Dashboard:** `launchRegions()` and `reportsCapacity()` in `lib/api.ts`
are how the forms read a catalog entry. The GCP launch form picks the same
default GPU and zone as before; it no longer says "out of capacity" or
offers a capacity watch for a type that is simply not offered.

**Kept:** the checker's `unanswerable` status, for watches stored before
the route refused them.

### The frozen-template lookup checks its cache before the database

**Decided:** `serving.template_for_task` returns a cached frozen spec by
the task row's own `capsule_id`, before loading anything.

**Why:** the dispatcher asks on every tick for every running and queued
task, and the lookup loaded and hashed the whole capsule first. For a
settled run that is its entire log.

### Superseded by this entry

- The 2026-08-24 capsule entry and the first round's data-integrity#5
  note, where they say the capsule list reports result integrity.
- The first round's hand-over notes that `POST /watches` accepts a GCP
  watch and that `/instance-types` publishes GCP zones as
  `regions_with_capacity`.


## 2026-12-10 — Phase 116: the universal model gateway

The `/v1` proxy spoke one protocol (OpenAI Chat) to one server per request,
opened and closed an SSH forward around every call, and rewrote every
request's `model` to the base model id. Phase 116 makes it a gateway:
Anthropic Messages, OpenAI Responses and Embeddings alongside Chat, over
pooled tunnels, with LoRA adapters routable by name, a small reliability
middleware, replica choice, and one telemetry row per request.

Verified against real clients in mock mode (no spend): Claude Code 2.1 over
`/v1/messages` and Codex CLI 0.160 over `/v1/responses` each completed a
turn through the gateway. Reviewed in three adversarial rounds (seven
areas, then the three the first round never reached, then three gaps a
completeness pass named); about 60 findings were fixed, and the decisions
below are written as the code stands after them. NOT verified on hardware: every engine-specific
detail below (vLLM, SGLang and llama.cpp endpoints, metric names and
flags) comes from reading the engines' source at their December 2026
tags, not from a running server.

### Module layout: six modules, and routes outside main.py

**Decided:**
- `gateway_middleware.py`: the canonical event layer, think splitting,
  tool repair, the OpenAI re-encoder, the token estimator. Pure.
- `gateway_anthropic.py`, `gateway_responses.py`: one protocol each, both
  directions. Pure.
- `gateway_balance.py`: `/metrics` parsing, affinity, replica choice. Pure.
- `gateway_router.py`: resolution and aliases (pure functions), and the
  `Gateway` class that does the I/O: readiness, load reads, failover,
  telemetry, the Responses store, LoRA calls.
- `gateway_api.py`: the `/v1` routes.
- `loras.py`: the adapter name rule and path jail. Pure.

**Alternatives:** one `gateway_middleware.py` holding all translation (the
brief's layout); the routes in `main.py` like every other route.

**Why:** each protocol translator is about 600 lines and shares only the
canonical layer; one file would be 2,500 lines with three unrelated
vocabularies. The routes share a streaming pipeline (prime, relay,
keep-alive, normalise, encode, log) that nothing else in `main.py` uses,
and `main.py` keeps the wiring plus the plain admin routes
(`/gateway/metrics`, `/gateway/aliases`, the LoRA routes). `/v1` routes
hold no rules: every rule is in the module they call.

### One canonical form between protocols

**Decided:** every upstream reply, streamed or whole, becomes the same
event sequence (`StreamStart, ReasoningDelta, TextDelta, ToolCallEvent,
Finish | StreamError`), and each protocol encodes from that. A
non-streamed reply runs through the same state machines as a stream.

**Why:** three protocols times two delivery modes is six translators if
each is written directly, and the reliability middleware would have to be
written six times with six chances to disagree. With one canonical form it
is written once.

**Tool calls are held until the turn ends and emitted whole.** Only a
complete call can be validated or repaired, and a client must never be
handed half an argument string that later turns out not to be JSON. Cost:
a tool call's arguments arrive in one delta, not token by token. Text and
reasoning still stream as they arrive.

### TunnelPool lifecycle

**Decided:** one SSH port forward and one `httpx.AsyncClient` per
(instance, remote port), owned by the instance's `ManagedConnection`
(`connection.tunnels`), opened on first use.

- **A tunnel dies with its SSH session.** `ManagedConnection` gained
  `on_disconnect(callback)`; the supervisor fires it in a `finally` around
  `wait_closed()`, so a drop, a `redial()` and a `close()` all end every
  tunnel on that session. The listening socket closes synchronously; the
  HTTP client is closed on the event loop, and `close()` waits for that.
- **Second line of defence:** each tunnel remembers the session it was
  opened on, and one from an older session is never handed out, even if no
  callback fired.
- **A drop while a forward is being opened** would leave a listener the
  end-of-session sweep never saw. The pool checks the session again after
  the forward returns and closes the late listener.
- **Timeouts:** connect 5 s (a loopback connect slower than that is a dead
  forward), read 600 s (a model can think for minutes between tokens).
- **`keepalive_expiry` 3 s.** Model servers (uvicorn) close an idle
  keep-alive connection after 5 s. Expiring ours first means a request
  never rides a socket the server already hung up on. There are no
  automatic retries of a generation request.
- **`trust_env=False`:** a proxy variable in the environment must never
  capture loopback traffic to a tunnel.

**Alternatives:** a pool on the Orchestrator keyed by (instance id, port);
keeping the per-call forward.

**Why on the connection:** the connection already IS the instance, and it
is the only object that knows when the session ends. A pool elsewhere
would have to be told, and "told" is how leaks happen.

### Every chat stream yields whole SSE events

**Decided:** `ModelClient.chat_stream`, `ExternalBrainClient.chat_stream`
and the subagent engine's local stream each yield one complete SSE event
per item, ending in a blank line (`model_client.sse_events`).

**Before:** the instance client yielded lines (a blank line arrived as a
bare `"\n"`), the brain client appended `\n\n` to every non-empty line,
and the subagent engine dropped blank lines altogether, so a relay of it
was not valid SSE.

### `SubagentModelClient` is deleted

It had zero callers in `app/` and `tests/`. It was also the only reason
`model_client.py` imported `subagent_engine`, which is what forced the
engine to import the client lazily.

### Model resolution, and the LoRA fix

**Decided:** `gateway_router.resolve`, in this order:
1. an instance id (`<id>` or `<id>:<port>`);
2. a name a server answers to, from its OWN `/v1/models` listing (base
   models and adapters), or the model id Manifold registered it under;
3. a configured alias;
4. a `local:<endpoint>/<model>` ref;
5. the only model there is.

**The bug:** every request was rewritten to `endpoint["model_id"]`, so a
LoRA adapter could not be reached at all: asking for `coder` ran the base
model. Now a request that names an adapter sends the adapter's name
upstream, in the engine's own spelling: vLLM routes on the bare name,
SGLang on `<base>:<adapter>` (`loras.upstream_model_name`).

**The served name comes from the server, not the registry.** The
dispatcher's readiness probe already fetched `/v1/models`; it now keeps
the full list (`served_ids`, and `(id, parent)` pairs). A server started
with `served_model_name` answers to that name, and the gateway uses it.

**The lenient fallback is narrower than it was.** Before: "one endpoint
exists, so any name routes to it". Now: exactly one NAME is served across
the whole fleet. One server with an adapter loaded is two names, so an
unknown name there is a 404 listing both, never a guess. This is what lets
Claude Code's `claude-sonnet-4-5` reach a single local model with no
configuration; with more than one model, an alias says which.

**A served name wins over an alias of the same name.** An alias cannot
shadow a model that is really there.

### Aliases, and paid APIs are explicit-only

**Decided:** aliases are stored in the `preferences` table (key
`gateway`), edited with `PUT /gateway/aliases` (admin, audited). An alias
maps a name to an ordered list of targets; the first usable one answers
and the rest are fallbacks.

**A paid frontier API is never a silent fallback. Three separate locks:**
1. An alias that lists an `api:` target must set `allow_paid: true`, or
   the save is refused (422). Not ignored at request time: refused.
2. `api:<name>` cannot be requested directly (403).
3. At resolve time an `api:` target in an alias without `allow_paid` is
   skipped with a reason, so a hand-edited database row cannot pay either.
An unknown model name never falls through to an API.

**A stored config that no longer validates is not served.** If an API
brain was removed from config.yaml, its aliases read as "no aliases"
until fixed. Aliases silently pointing somewhere else would be worse than
none.

**Why the database, not config.yaml:** the same reason as preferences
(Phase 37): a UI and an API must not rewrite a commented YAML file.

### Failover: only before the first byte, and only when the request provably did not run

**Decided:** a request moves to the next replica (or alias target) in
exactly two cases:
1. the server answered 502/503/504/529 ("not now");
2. the request provably never reached a server
   (`ModelClientError.unreachable`).

A deliberate answer (400, 404, 422) is final. A request that was SENT and
then timed out or lost its connection is final too: it may have run, or be
what killed the server, and replaying it on each replica in turn (or on a
paid API at the end of an alias) would run it again. Once a replica has
produced its first event, its stream is the stream; a later failure is
reported to the client in its protocol and logged as an upstream failure.

**What "never reached" means through an SSH tunnel:** the local end of a
port forward always accepts, so a model server that is down looks exactly
like one that died mid-request: `RemoteProtocolError`. The client tells
them apart with two facts together: the connection closed within a second
of the request going out, AND the instance, asked directly over SSH
(`open_connection`), refuses the port. A connect error, or no SSH session
at all, is unreachable on its own.

**A replica that failed over is forgotten,** so the next request asks
whether it is alive instead of trying it first again for the 30 seconds
its old "ready" verdict would have lasted.

**Why this strict:** the first version retried on any status-less error.
A review round pointed out that a request which OOMs a server would then
be replayed onto every other replica.

### Fast failures are HTTP errors; slow starts still get headers

**Decided:** before a streaming response starts, the gateway waits up to
2 seconds for the first upstream event. A failure in that window is a real
HTTP error in the client's protocol, and so is a refusal the server sends
AS its first event (SGLang answers 200 and puts some refusals there).
After the window the response starts (200, headers, and for Anthropic
`message_start`) and any later failure is an in-stream error event.

**Keep-alives go out whenever the CLIENT has been sent nothing for
`gateway.ping_seconds`,** whether the model is silent or busy: `event:
ping` for Anthropic, an SSE comment otherwise. The busy case matters
because tool calls are held until complete, so a model writing a long one
streams steadily to the gateway while the client sees nothing. Zero or
less turns keep-alives off; a positive value is floored at one second.

**Known limit:** Claude Code's event watchdog accepts pings in place of
events for only about ten minutes. A single tool call that takes longer to
generate than that is still aborted by the client.

**Why both:** a model server refuses a prompt that does not fit
immediately, and Claude Code must see that as a 400 reading "prompt is
too long" to compact and continue. But a long prefill must not hold the
headers back: Claude Code abandons a request with no response in 5 to 6
minutes.

### Anthropic Messages: translation fidelity

- **`message_start` carries null token counts.** The prompt size is not
  known until the model server reports usage at the END of its stream.
  Anthropic's schema says `input_tokens` is a number there; sending 0
  would be a value standing in for "unknown", which this project does not
  do. The real counts arrive in `message_delta`, and both SDKs merge
  them. Verified with a real Claude Code client, which reported the right
  total.
- **`input_tokens` excludes cache reads**, as Anthropic defines it:
  OpenAI's `prompt_tokens` minus `cached_tokens`, with
  `cache_read_input_tokens` set to the latter. `cache_creation_input_tokens`
  is always null: local engines do not report it.
- **`cache_control` is dropped.** A local server caches prefixes on its
  own. What matters instead is that translation is deterministic and
  append-only, so the prefix a server has cached stays byte-identical on
  the next turn. There is a test for exactly that.
- **Thinking blocks carry `signature: ""`.** There is nothing to sign.
- **Mid-conversation `system` messages stay where they are.** Hoisting
  one to the top would change the cached prefix before it.
- **Server tools are dropped and named** (`X-Manifold-Dropped-Tools`),
  never silently. Forcing a tool the model cannot be offered is a 400.
- **PDF documents are a 400**, not a silent drop.
- **`thinking.budget_tokens` is not enforced** (local engines have no
  thinking budget); `enabled`/`disabled` map to
  `chat_template_kwargs.enable_thinking`.
- **A context overflow is reworded** to `prompt is too long: N tokens > M
  maximum`, the phrase Claude Code matches on.
- **`max_tokens` is cut to fit when the prompt itself fits.** Model
  servers refuse a request whose prompt PLUS `max_tokens` exceeds the
  context. Claude Code asks for 32,000 output tokens, so against a 32K
  model every request was refused, and the refusal was then reworded to
  "prompt is too long", which made Claude Code compact a conversation
  that fit. When the server's refusal itself shows the prompt fits, the
  gateway retries once with `max_tokens` set to the room left (minus 16),
  and says so in `X-Manifold-Max-Tokens`. `max_tokens` is an upper bound
  in every protocol, so asking for what fits is within the request. This
  applies to all three chat protocols. A prompt that is too long on its
  own is never retried.
- **`output_config.format` (json_schema) becomes `response_format`,** and
  `strict` on a tool is passed on. Both were silently ignored at first.
- **`is_error` on a tool_result is put into words** ("Error: ..."),
  because a chat tool message has no error flag and the model otherwise
  cannot tell the call failed. `tool_reference` blocks (Claude Code's
  tool search) are rendered as text, not refused.
- **A tool call whose arguments are not a JSON object is an error**
  (Anthropic's `input` must be an object). An invented `{}` could run a
  tool with the wrong input.
- **`count_tokens`** uses the model server's tokenizer when it has a way
  to count (vLLM and SGLang `/tokenize`, llama.cpp's
  `/v1/chat/completions/input_tokens`), else a deterministic estimate
  (3.5 UTF-8 bytes per token plus 4 per message). The
  `X-Manifold-Token-Count` header says which. llama.cpp answers
  `/tokenize` with an empty list for a chat body; that is never read as a
  count of zero.

### OpenAI Responses: translation fidelity

- **Events:** `response.created`, `response.in_progress`, then per item
  `output_item.added`, its deltas (`output_text.delta`,
  `reasoning_text.delta`, `function_call_arguments.delta`),
  `output_item.done` with the COMPLETE item, then `response.completed`,
  `response.incomplete` (truncation) or `response.failed`. Codex acts on
  `output_item.done`, not on deltas, so every done item is whole.
- **A mid-stream failure is `response.failed`,** never the `error` event:
  Codex ignores an `error` event with an unknown code and waits for the
  stream to time out. A context overflow carries the code
  `context_length_exceeded`, which Codex does not retry.
- **`usage` is present only when the server reported both sides,** and
  its detail objects only when the server reported them. Codex requires
  integers when `usage` is present, so "absent" is the truthful form.
- **`previous_response_id`** is served from a SQLite table
  (`gateway_responses`): the conversation as chat messages, without the
  system message. Kept `gateway.response_ttl_hours` (24), readable only by
  the principal that created it; another principal's id is the same 404
  as an unknown one. `instructions` are not inherited, as OpenAI defines.
  `store: false` keeps nothing, and a conversation over
  `gateway.response_max_bytes` is not kept; in both cases the Response's
  own `store` field says false, decided before the response starts.
- **Built-in tools** (`web_search`, `local_shell`, custom grammars) are
  dropped and named; an input item the gateway cannot represent is a 400.
- **`namespace` tools are flattened, not dropped.** Codex sends each MCP
  server's tools (and newer builds every function tool) as a namespace
  entry holding function tools. Those are client-run tools like any
  other: their members are offered to the model, and a call to one comes
  back carrying its `namespace`. Dropping them, as the first version did,
  silently removed every MCP tool.
- **System and developer messages sent in `input` are part of the stored
  conversation** and survive `previous_response_id`; `instructions` do
  not. The ones that open a conversation are merged with the instructions
  into one leading system message (several chat templates accept a system
  message only in first position); one that arrives in a later turn stays
  at that turn, so the prefix the server has cached is not disturbed.
- **The store is bounded three ways:** one conversation
  (`response_max_bytes`, with a quarter kept free for the reply so `store:
  true` stays true), age (`response_ttl_hours`; 0 keeps nothing and says
  `store: false`), and the whole table (`response_store_max_bytes`,
  oldest evicted first, only as many as needed). Each row carries its
  size, so the total is a sum of integers and never a read of every
  conversation.
- **Keep-alives are SSE comments.** openai-python raises on an event with
  no JSON data.

### Tool repair: the safety boundary

**Decided:** the middleware repairs SYNTAX and nothing else.

It will:
- unwrap arguments in a markdown code fence;
- remove trailing commas;
- decode arguments double-encoded as a JSON string;
- read an empty argument string as `{}`, for a tool with no required
  fields;
- turn a `<tool_call>{...}</tool_call>` left in the text into a call, but
  only when ALL of these hold: it is complete, names a tool the request
  declared, has object arguments, carries every required field, starts its
  own line, is outside any fenced code block, and nothing but whitespace
  or further calls follows it to the end of the reply.

It will not:
- call a tool that was not declared;
- fill in a missing required field;
- guess at arguments that do not parse (Chat and Responses pass the
  model's string through; Anthropic reports an error);
- accept `NaN` or `Infinity` as JSON (Python's parser does; nothing
  downstream can read them back);
- hand out a call the model did not finish: one cut off by the token
  limit is dropped (the reply ends as truncated), and when the stream is
  cut, no held call is handed out at all;
- touch text that does not begin with `<think>` (a `<think>` mentioned
  mid-answer is content).

**Why the position rules for leaked calls:** the first version recovered
a `<tool_call>` block found anywhere. A review round showed the result: a
model explaining "I would emit ```<tool_call>{"name": "bash", ...
"rm -rf ~/project"}</tool_call>``` but I will NOT run that" had the
command handed to the client as a live call. A model that calls a tool
stops talking; one that is quoting keeps going, or is inside a code
block. Because the last rule can only be judged at the end of the reply,
recovered calls are emitted then, like every other call.

Every repair is counted (`tool_repairs_count`). `X-Manifold-Raw: 1` turns
the middleware off, and it is off on its own for `n > 1` and `logprobs`
(rewritten text would leave logprobs describing tokens that are gone).

**Why this boundary:** a repaired call runs a tool on someone's machine.
A wrong repair is worse than a failed call, because a failed call is
visible and a wrong one is not.

### Replica choice: affinity first, shed only on evidence

**Decided:** rendezvous hashing of a session key picks a "home" replica.
The key is the client's own cache key when it sent one (Responses
`prompt_cache_key`, Anthropic `metadata.user_id`), else a hash of the
system prompt, tool names and first user message. A session leaves home
only when home's own `/metrics` say it is saturated (`shed_waiting`
requests waiting, or KV usage at `shed_kv_usage`) AND another replica is
KNOWN to be in better shape.

**Unknown is not idle.** A replica whose `/metrics` could not be read
(error, timeout, an engine without the page) is never a spill target, and
an unreadable home is never shed from. A spill target must also report the
very gauge home was shed for: a replica that reports a queue length but no
KV usage says nothing about whether its cache is emptier.

**Reading load never holds a request up twice.** Reads are cached
`metrics_ttl_seconds` (5 s), failures included; a page slower than
`metrics_timeout_seconds` counts as unread. Only a replica never read
before is waited for. An older reading is refreshed in the background, one
read at a time per replica, and a reading more than three TTLs old counts
as unknown. So a replica whose `/metrics` hangs costs the first request a
moment and nobody after it. `GET /gateway/metrics` reports each reading
with its age, and forgets replicas that are gone.

**Why affinity at all:** a model server reuses the KV cache of a prefix it
has already seen. Round-robin would send every turn of an agent session to
a replica that has to recompute the whole history.

**Why rendezvous hashing:** adding or losing a replica moves only the
sessions that lived on it.

**Metric names read:** vLLM `vllm:num_requests_running/waiting`,
`vllm:kv_cache_usage_perc` (a 0-1 fraction despite the name; older
`gpu_cache_usage_perc` also accepted); SGLang `sglang:num_running_reqs`,
`num_queue_reqs`, `token_usage`; llama.cpp `llamacpp:requests_processing`,
`requests_deferred` (current builds export no KV gauge, so KV usage is
unknown there). A usage value outside 0-1 is dropped, not rescaled.

### Telemetry: one row per request, null for unmeasured

**Decided:** `proxy_requests` gets one row per gateway request, written
once in a `finally`. `GET /gateway/metrics` returns the rows, a summary
and the cached replica loads.

- `ttft_ms` exists only for streamed requests.
- `tokens_per_sec` = completion tokens / (total - ttft), and only when all
  three were measured. A non-streamed request has none: its total time
  includes queueing and prompt processing, and dividing by it would
  understate speed by an unknown amount.
- Token counts are null when the server reported no usage;
  `cached_tokens` is null unless the server reported the detail (vLLM
  needs `--enable-prompt-tokens-details`, SGLang `--enable-cache-report`).
- `tool_calls_count` of 0 is a measurement (a reply with no calls); null
  means no reply was produced.
- The summary's averages are SQL `AVG`, which skips NULLs and is NULL
  over none, with a `*_measured` count beside each.
- The upstream is always asked for a usage chunk
  (`stream_options.include_usage`); the chunk is forwarded only to a
  client that asked.
- A telemetry write that fails never fails the request.
- **A failure is recorded as `error_code` plus a sentence of the
  gateway's own.** A model server's own error text is returned to the
  client that sent the request and is NOT stored: validation errors quote
  the request back, and this log outlives the request and is read by
  other people. Viewers see `error_code` only; the sentence is absent for
  them, not blanked.
- `requested_model` is cut at 256 characters, and `model` must be a
  string.
- `protocol` and `since` filter the rows AND the summary, so both halves
  of one response describe the same requests. `since` is parsed as a
  time and compared in UTC.

**Per-request audit rows are gone.** The proxy wrote one `openai_proxy`
audit row per request; an agent loop makes thousands. The request log
carries the principal now. The audit log keeps actions: alias changes and
LoRA loads, including refused ones.

**Callers through the proxy key are attributed as `proxy_key`,** minted
principals by name, an open backend as `anonymous`.

### Runtime LoRA loading

**Decided:** `POST /instances/{id}/loras/load` and `/unload` (operator).

- **Name:** `^[a-zA-Z0-9._-]{1,64}$`.
- **Path jail:** the path must be absolute and, after normalising, strictly
  inside `/data/outputs/` or `/data/models/` as the serving container sees
  them. A path containing `..` is refused even when it would normalise
  back inside; so are the roots themselves, control characters, and
  anything that is not a path (an HF repo id, a URL). Checked before
  anything is sent, and a refusal is audited.
- **Engine by template:** `vllm-serve` uses `POST /v1/load_lora_adapter`
  (200 with a plain-text body on success), `sglang-serve` uses
  `POST /load_lora_adapter` and checks the body's `success`.
  `llamacpp-serve` is a 409: llama.cpp cannot load a new adapter while
  running. A registered endpoint (engine unknown) tries vLLM, then SGLang
  on a 404.
- **After any call that reached the server the readiness entry is
  dropped,** success or not (a load that timed out here can still finish
  there), so the server's new model list is read on the very next request
  and the adapter is routable (or gone) at once, not after the 30 s
  readiness TTL.
- **A name that already means something is refused (409).** A LoRA name
  becomes a model name the gateway routes by. It may not be an instance
  id (rule 1 would send requests for it to that instance's base model and
  the adapter could never be reached), a name another server answers to
  or is registered under (requests would be split between two different
  models), or an alias (an operator loading an adapter must not take over
  a name an admin pointed elsewhere).
- **A server's own 404 is not "no such route".** On a server whose engine
  is unknown the client tries vLLM's route, then SGLang's. A 404 in the
  server's error envelope (vLLM: no adapter at that path) is the answer;
  only the web framework's bare 404 means "try the other dialect". The
  engine is read from the server's own model list (`owned_by`) when the
  template cannot say.

**SGLang's admin key is a constant, and that is deliberate.** SGLang 1.0
serves its LoRA endpoints only to a caller holding the server's admin
key, and refuses them when started without one. `sglang-serve` starts the
server with `--admin-api-key manifold-loopback` when `enable_lora` is set,
and the client sends it. It is not a secret and is not treated as one: the
server listens on the instance's loopback only, and the one path to it is
the managed SSH connection, which is the actual access control.

**`subagent_engine.ensure_adapter_loaded` was wrong in three ways:** it
posted to a path no engine serves (`/v1/lora/adapters/load`), sent the
adapter's NAME as its path, and only ran for local endpoints. It now asks
the server what it serves first, loads only with a real path that passes
the same jail, works over the managed SSH forward, and speaks either
engine's dialect.

### The mock model server is faithful

**Decided:** `MockModelClient` answers `/v1/models` with the model the app
says is served on that port (and any adapter loaded since), ends streams
with a finish chunk, honours `stream_options.include_usage`, and counts
its usage (in words) instead of reporting `prompt_tokens: 0`. Tests script
it with `queue_reply` and `queue_error`.

**Why:** the gateway routes by what the server says it serves. A mock
that answers to a fixed name regardless of what was deployed would make
every routing test pass for the wrong reason.

**One shared mock, one view per instance.** The app hands every instance
the same mock object. Each instance gets a scoped view of it that lists
only what that instance serves and keeps its own loaded adapters;
otherwise two instances serving different models would both list both,
and the gateway would balance requests for one model onto the other. A
tool result is answered with text, not with the same tool call again, so
an agent pointed at mock mode can finish a turn.

### Smaller decisions from the review rounds

- **Only LF ends a stream line.** httpx's `aiter_lines()` also breaks at
  U+2028, U+2029 and U+0085, which are legal inside a JSON string and
  which model servers write raw. A chunk carrying one was cut in two and
  silently lost (text, or a fragment of a tool call's arguments). Every
  streaming client now splits bytes at LF itself (`sse_lines`).
- **A request that is not valid Unicode is a 400** before anything else
  (a lone surrogate: a string cut mid-character). No model server could
  be sent it.
- **A readiness probe never holds up requests for other models.** Probes
  run as their own tasks; a request waits `readiness_wait_seconds` (2 s)
  at most and otherwise goes on with what was last known. A server whose
  model list is unknown also blocks the lenient rule on a multi-server
  fleet: "cannot tell yet" (503) is the truthful answer, not "the only
  model" and not "no such model".
- **A stored alias that stops validating is refused, not forgotten.** It
  is listed under `invalid` with the reason, and a request for its name
  is a 503, never answered by whatever model happens to be running. The
  other aliases keep working.
- **In mock mode `/v1` is as open as every other route.** The API token
  outlives a real-mode start, and a demo that demands it on `/v1` only
  helps nobody. A proxy key, set on purpose, is still enforced.
- **A pooled tunnel keeps a loopback port open for the SSH session,**
  where the old per-call forward opened one only during a call. It is
  loopback on the user's own machine, the same exposure a local model
  server has; it is noted here because the model server behind it has no
  auth of its own.
- **`on_disconnect` fires exactly once per session,** and never when
  there was no session to end.

## 2026-12-10 — Phase 117: the Shadeform provider

Shadeform is an aggregator: one REST API and one API key in front of
about a dozen GPU clouds, plain SSH-able VMs, billed per second from a
prepaid wallet. It is registered as ONE provider named `shadeform` beside
`lambda` and `gcp`, and every launch on it goes through
`orchestrator.request_launch` like any other.

NOT verified on a real account. The contract was read on 2026-12-10 from
Shadeform's OpenAPI document, its docs pages, a live fetch of the public
catalog route and four open-source clients, then checked by a second
reader. No authenticated call has been made and no instance has been
launched, so every create, delete and error behaviour below is documented,
not observed. "To confirm at the first live launch" at the end of this
entry is the list.

### Names: `cloud:shade_instance_type` and `cloud:region`

**Decided:** a Shadeform machine type is the pair (cloud,
shade_instance_type), so Manifold's type name is the two joined by a
colon: `hyperstack:A100_80G`. A region is `hyperstack:montreal-canada-2`.
At launch the three parts go back to Shadeform as three separate fields,
spelled exactly as the catalog spelled them, and a region whose cloud is
not the type's cloud is refused before anything is sent.

**Alternatives:** an underscore, as SkyPilot does (`hyperstack_A100_80G`);
a slash; a bare region name with the cloud carried only by the type.

**Why:** the same shade_instance_type string repeats across clouds (59 of
them in today's catalog), so the name has to carry the cloud. An
underscore is ambiguous because shade types contain underscores. A slash
would break the first time a type name is put in a URL path. The colon
occurs in neither half: cloud names are lowercase letters, shade types
are letters, digits and underscores. A region is qualified too because a
Shadeform region name means nothing outside its cloud, and a launch row,
a policy allowlist or an audit line that says `hyperstack:oslo-norway-1`
needs no second column to be read. A catalog row whose own name contains
a colon is skipped, so the split can never be wrong.

### Which catalog rows Manifold offers

**Decided:** a row is offered only if it is an NVIDIA GPU virtual machine
with a CUDA image, on a cloud other than `lambdalabs`. Left out:

- CPU-only rows (21 today). Manifold launches GPUs.
- `lambdalabs` (23 rows). Manifold already drives Lambda directly, with
  persistent filesystems and the user's own account. The same hardware
  through Shadeform is the same capacity pool at the same list price,
  scratch-only, logged in as a different user and billed to a different
  wallet. It adds no capacity, only a worse way to launch the same box.
- Bare-metal rows (7, all 8-GPU). How, or whether, the startup script
  runs on bare metal is not documented, and those rows advertise the
  longest boots. Revisit after one has been launched by hand.
- Non-NVIDIA accelerators (one Intel Gaudi row). The boot script, the GPU
  probe and the container runtime are all NVIDIA's.
- Rows with no `*_cuda*_shade_os` image (none today besides the Gaudi
  row), and rows missing a number the spec needs (price, GPU count, VRAM,
  vCPUs, RAM). A missing number is never filled in with 0.

Flex VMs are offered: they are VMs.

**Why the rule is in one function (`skip_reason`):** the same function
answers the catalog and the launch, so a type that is not listed cannot
be launched by naming it.

### Availability is a capacity reading, re-read just before a launch

**Decided:** `regions_available` holds only regions whose `on_demand`
entry says `available: true`, and `reports_capacity` is true. Spot entries
are ignored. A region listed twice counts once, and if its entries
disagree it counts as not available. Nothing is cached. `launch_instance`
re-reads the row for its own type immediately before creating, and
refuses with `ProviderCapacityError`, before anything is sent, when the
region is no longer available. A region the row does not list at all is
a plain `ProviderError` naming the regions it is sold in (review fix
pass below): it is never sold there, so there is nothing to wait for.

**Why:** Shadeform documents the flag as "can be launched in this region
right now". Two fetches 50 minutes apart showed 26 of 727 on-demand flags
flipped, so a catalog the user chose from a minute ago is already a
guess. The live catalog really does repeat a region (hyperstack
H100_sxm5x8 lists Montreal twice), and a spot-only region must never make
an on-demand launch look possible.

### What a launch sends, and what it never sends

**Decided:** `POST /instances/create` with `cloud`, `region`,
`shade_instance_type`, `shade_cloud: true`, `name`, `os`, `ssh_key_id`,
`tags: ["manifold"]`, and Manifold's existing boot script as
`launch_configuration` of type `script` (base64).

- `os` is always chosen and always sent: the newest Ubuntu, then the
  newest CUDA, among the type's `*_cuda*_shade_os` images. Which image is
  the default when `os` is omitted is not documented, and some clouds
  also list bare `ubuntu22.04` images whose contents are not documented.
- `shade_cloud: true` is sent explicitly because its default is not
  documented.
- The script is refused with a `ProviderError`, before the create call,
  if it is over 40000 characters once encoded. What Shadeform does with a
  longer one is not documented. Today's script is about 31800 characters
  (32400 with the Tailscale block); a test fails if it outgrows the limit.

Never sent:

- `queue_window`. It lets Shadeform start a billable machine later, on
  its own, outside Manifold's budget and concurrency guards. Manifold has
  its own capacity queue.
- `rental_type`. Omitted means on-demand; spot is never requested.
- `volume_ids` (see storage below).
- `auto_delete`. A provider-side deletion would skip the rule that
  termination saves before it destroys.

### Create is not idempotent, so an unconfirmed create is looked up

**Decided:** if the create call times out, answers 5xx, or answers 200
without an id or with a body that is not JSON, the adapter lists the
account's instances. A tagged, non-deleted instance with the exact name
this create sent is the one just created, and the launch continues with
it. If there is none, or the listing fails too, the adapter raises
`ProviderCreateUnconfirmed` carrying that name, and the launch records
that a machine may exist (review round two, below). None of these is a
`ProviderCapacityError`. (Until review round three, an instance missing
from the listing meant "nothing was started. Launch again." A listing
read a moment after a create the client gave up on proves nothing; see
round three below.)

Every create sends a name no other create has: the launch's name made to
fit Shadeform's rule, then a dash and 8 random hex characters (review
round two). Before that, every deploy of one model sent `serve-<model>`,
and the lookup could take an older running machine for the new one. The
launch pipeline gets that name before the create (`create_name`, review
round three), so the boot script's tailscale hostname is the same name.

**Why:** create has no idempotency key. A blind retry after a timeout can
start a second billable machine.

### Capacity, money and the 409 nobody has seen

**Decided:** failures are classified by HTTP status alone; no response
body is ever matched against text.

- 401 and 403: `ProviderUnavailable`, with where to make a new key.
- 5xx, a timeout, a body that is not what the route returns:
  `ProviderUnreachable` (below).
- A 409 at create ("the operation was refused"): the adapter re-reads the
  catalog row. If the type is now unavailable in that region the refusal
  is a `ProviderCapacityError`; otherwise it is a plain `ProviderError`
  quoting Shadeform's `error` and `error_code` and pointing at the
  billing page. If the re-read fails, it is a plain `ProviderError`.

**Alternatives:** treat every 409 as capacity; match the error text.

**Why:** Shadeform publishes no error codes. Capacity, a low balance and
an account limit all arrive as the same 409 with free text. Calling all
of them capacity would make the retry loop spin on an empty wallet, which
`base.py` forbids. The catalog is the one independent signal: the type
was available a moment before the create (the pre-flight read), so a
flag that reads unavailable right after the refusal is evidence of a
stockout. It can still be wrong (a flag can flip for unrelated reasons
while the real cause is the balance), and the retry loop is bounded, so
the cost of a wrong guess is a few retries and a "no capacity" message.
The refusal's status, text and code are logged at info (they hold no
secret) so the real codes can be learned. **This mapping must be
confirmed at the first live launch and then tightened to match the
code.**

A creation that fails later, asynchronously, shows up as status `error`
with a free-text `status_details`. That is covered next.

### Status mapping, and the instance that failed to exist

**Decided:** `creating`, `pending_provider`, `pending` are `booting`;
`active` is `active`; `deleting` is `terminating`; `deleted` is
`terminated`; `error` is `unhealthy`; anything else is `unknown`.

- `error` means creation failed after Shadeform's own retries, and the
  record still exists and must be deleted explicitly. Whether it bills is
  not documented. `unhealthy` is Manifold's word for "exists, counted by
  the guards, never usable": the boot wait ends at once, the launch
  fails with Shadeform's own explanation in the error
  (`CloudInstanceInfo.status_detail`, new), no stop time is written, and
  the record stays listed until someone terminates it. Manifold does not
  delete it on its own in this phase.
- `unknown` counts as running (`is_running`). The spend guards read that
  property, and "not running" is the one wrong answer that lets a launch
  through on top of a machine that may be billing.
- `deleting` rows are in the list Shadeform returns. They are kept as
  `terminating`, which is not running, not counted and not a card.

**Known gap:** a launch that fails asynchronously with a capacity message
fails outright. It does not fall through to the next fallback type,
because the reason is free text. The pre-flight availability read is what
keeps this rare.

### Terminate says "terminated" only when Shadeform said so

**Decided:** delete is `POST /instances/{id}/delete`. A 200 (its body is
empty and is not parsed) or a 404 is success. Anything else is not: the
adapter looks at the instance once more, and unless it is gone or
`deleting` it raises, with "NOT terminated" in the message. An instance
that is still `creating` cannot be deleted, so terminate waits up to 45
seconds for it to move on and then says it is still creating. An instance
without the `manifold` tag is refused and never sent a delete.

**Why not branch on 409:** the docs say an instance "cannot be deleted
while it is creating" but give no status code for it. The rule "only 200
and 404 are success" needs no guess.

### Only Manifold's instances exist

**Decided:** every launch is tagged `manifold`. List, get and terminate
see only instances with exactly that tag, plus ids this process created
(tags are not a required field of the instance object). Filtering is done
here because the list route has no tag filter.

**Why a plain word:** the allowed characters in a tag are not documented.
`manifold=<id>` was the first idea and nothing says `=` is legal.

The list is read with `limit=100` and an offset until a short page, and
goes on while `total` promises more. A page that fails fails the whole
listing; a partial list would let the reconcile sweep write off whatever
was on the missing page. A 200 with no `instances` field is unreadable,
not an empty account.

### ProviderUnreachable: a new subclass, for the reconcile sweep

**Decided:** `ProviderUnreachable(ProviderUnavailable)` in `base.py`.
The Shadeform adapter raises it for a timeout, a 5xx or an undecodable
body, and raises plain `ProviderUnavailable` only for no key. A refused
key (401/403) raises `ProviderAuthRefused`, a subclass of
`ProviderUnreachable` (changed in the review fix pass below; it used to be
plain `ProviderUnavailable`). `instances_with_state` catches the subclass
first and puts the provider in neither the listed set nor the unavailable
set.

**Alternatives:** raise `ProviderUnavailable` for everything, as the brief
words it; raise a non-`ProviderError` exception for outages, as the GCP
adapter effectively does.

**Why:** every guard that catches `ProviderUnavailable` wants both cases
treated alike (nothing was read, conclude nothing), and they still are.
The reconcile sweep is the exception. It reads plain "unavailable" as
"this provider cannot be read at all, so it runs nothing of ours" and
stops waiting for it (`_may_conclude`). That is right for a provider with
no key and wrong for one that timed out once: it may be running the very
box about to be written off, and one 503 would have reaped every adopted
connection. A subclass keeps the brief's mapping true for every caller
and gives the sweep the one distinction it needs.

### The login user and port are dial-target data

**Decided:**
- `CloudInstanceInfo` gains optional `ssh_user` and `ssh_port`. The
  adapter copies what Shadeform reported, or leaves None. None means the
  configured default (`ssh.username`, port 22). Lambda and GCP never set
  them.
- `ConnectionManager.dial_login(instance)` returns (user, port).
  Direct SSH returns both as reported. Tailscale returns the user and no
  port: `ssh_port` describes the public address (a cloud's port forward),
  and the tailnet reaches the box itself.
- `ManagedConnection` takes `username` and `port`. A port is passed to
  asyncssh only when one was given, so a Lambda or GCP dial is unchanged.
- Host-key pins are stored under `[host]:port` for a non-default port
  (OpenSSH's own spelling), so two machines behind one address do not
  share a pin.
- The IDE attach block writes the connection's own user and port.

**Why in the ConnectionManager:** CLAUDE.md says connection modes differ
only in the dial target, and the port genuinely differs by mode. Deciding
it in the orchestrator would have been a mode branch outside the swap
point. The contract test that pins the manager's public surface now names
`dial_login` beside `dial_target`.

**Never invented:** the docs show a non-`shadeform` login in one example,
and their own active example has `ssh_port: null`. A null user is not
replaced with `shadeform`, and a null port is not replaced by the adapter
(the dial falls back to SSH's default, as it does for every cloud).

**Never passed on unchecked** (review fix pass): a reported user that is
not a POSIX login name is left None, and the IDE attach block refuses to
write a user, host or instance id that is not one plain token.

### The boot script takes the login user as a parameter

**Decided:** `build_user_data(login_user="ubuntu")`. Every place the
script named the account (docker group, socket ACL, `/workspace/ephemeral`
owner, the sidecar unit's `User=`, the Claude CLI's home and `.bashrc`)
uses the parameter. A provider names its user in
`CloudProvider.boot_login_user` (None for Lambda and GCP, `shadeform` for
Shadeform) and the launch pipeline passes it. The value must be a plain
account name; it is written into a root script.

With the default the script is byte-for-byte the script from before the
parameter existed (checked against the previous commit's output, and
pinned by a test that swaps the name back).

**Why a constant per provider and not the instance's own `ssh_user`:** the
script is built before the instance exists, and `ssh_user` is known only
afterwards. If an instance ever reports a different user, the dial uses
the reported one and the script, built for `shadeform`, stops at its
first `chown` under `set -e`: the init marker is never written and the
launch fails at the provisioning gate instead of reporting ready. That is
the safe failure. It holds on Shadeform only since review round two: the
gate's cloud-init fallback used to promote such a box to active with a
warning (see "The provisioning gate waits for the marker on Shadeform"
below). On Lambda and GCP the fallback still promotes with a warning.
Home is assumed to be `/home/<user>`.

### Storage: scratch-only, said plainly

**Decided:** `filesystem_supported` is False on the Shadeform provider (a
new `CloudProvider` attribute, True by default). A Shadeform launch that
names a filesystem is refused by the orchestrator (the existing
scratch-only rule for any provider that is not Lambda or GCP) and again
by the adapter. Templates that mark a cache mount `fallback_ephemeral`
run as they do on any scratch box.

**Why not volumes:** Shadeform has persistent volumes, but they do not
fit how Manifold uses a filesystem. One volume per instance; same cloud
and region only; attach at launch only; which clouds have them at all
needs an authenticated call nobody has made; and the volume arrives as a
raw block device whose documented setup is `mkfs`, which would erase a
volume that already holds data. Wiring that up without a real account to
test against would be faking persistence.

### The key

**Decided:** `SHADEFORM_API_KEY` in `.env` only, read into
`Settings.shadeform_api_key` (excluded from the dataclass repr). It is
sent as the `X-API-KEY` header. The adapter's repr says only whether a
key is set; error text is built from the HTTP status and Shadeform's
words with the key scrubbed out (before the text is shortened to 300
characters, never after; see the review fix pass); httpx exceptions are
not chained,
because they hold the request and its headers. Instance and SSH-key
bodies are never logged or kept: they carry the startup script (which
holds the Tailscale auth key in tailscale mode), env values and the
private half of Shadeform's own managed key.

`POST /settings/shadeform-key` (admin) validates a key with one read-only
call (list instances), writes it to `.env`, hands it to the running
provider, audits the fact, and answers with presence and length only.

Without a key the provider makes no request at all, including to the
public catalog route: an install that never asked for Shadeform should
not be calling it. It is still registered, and explains itself through
`unconfigured_reason`.

**Every Shadeform key is an admin key** (there is no read-only kind), and
in tailscale mode the Tailscale auth key is stored by Shadeform inside
the startup script. Both are worth knowing before the first real launch.

### The SSH key is found by its material

**Decided:** Shadeform installs a registered key, named by id. The
adapter reads the account's keys, matches on key type plus base64 blob
(never the name or the comment), and registers Manifold's local public
key under a name nobody holds if it is missing. `ssh_key_id` is always
sent, and a launch with no local public key is refused.

**Why:** omitting `ssh_key_id` installs Shadeform's own managed key,
which Manifold cannot log in with: a paid box nobody can open. A
same-named stale key would do the same.

### To confirm at the first live launch

1. The status, `error` text and `error_code` of an out-of-capacity
   refusal and of a low-balance refusal at create. Then replace the
   catalog re-read with a match on the code.
2. Whether the startup script runs before or after `active` (the docs say
   both), and whether it runs again after a restart.
3. Whether an `active` instance always reports `ssh_user` and `ssh_port`.
4. What a delete answers while an instance is `creating`, and for an
   instance already deleted.
5. Whether `/home/shadeform` is the login user's home on every cloud, and
   whether the images really ship Docker, the driver and the toolkit (the
   script installs what is missing, as it does on GCE).
6. Whether a bare `GET /instances` is capped, and what `total` counts.
7. The body of a 401 for a wrong key (only the missing-key case has been
   seen).
8. Whether an instance in `error` bills.
9. That a catalog row lists every region its type is sold in, available
   or not. A region missing from the row is refused as "not offered
   there" rather than waited on as "no capacity" (review fix pass).

### Not done in this phase

- The dashboard has no Shadeform key form yet; the route exists.
- `orchestrator.terminate` picks the provider from the launch row and
  falls back to `lambda` for an adopted instance with no row. That was
  already wrong for an adopted GCP instance and is wrong for an adopted
  Shadeform one.
- The launch timeout is still one number for every cloud. Shadeform
  publishes a per-type boot range (300 seconds to several hours); nothing
  reads it yet.

## 2026-12-10 — Phase 117: cross-cloud smart placement (`provider=all`)

`GET /launch-options` and `POST /models/plan` can now be asked about every
configured cloud at once. The reading lives in `main.py`, the ordering in
the new pure module `placement.py`, and every guard stays where it was.
Nothing in this entry launches, queues, audits or stores anything.

### `all` is an explicit value, and leaving `provider` out means what it did

**Decided:** `provider=all` is the only thing that turns the cross-cloud
answer on. `GET /launch-options` with no provider still follows the
account's default provider and returns the same keys and the same row
shape as before. `POST /models/plan` and `POST /models/deploy` with no
provider draw new machines from the account's default provider, and gain
no new fields (changed in review round two; until then they planned over
every registered cloud, as in Phase 115, see below). `all` is not a
provider name: `request_launch` and `/models/deploy` refuse it like any
other unregistered name.

**Alternatives:**
- Make cross-cloud the default for `/launch-options`. Agents are taught to
  copy the first target into `launch_gpu`, and the launch form reads the
  one-cloud shape. Changing the default would move launches to another
  cloud without anyone asking.
- Treat `provider=all` on `/models/plan` as the same thing as leaving it
  out. The candidate set is the same, but an explicit cross-cloud question
  gets the stricter answer (outage map, spend limit, storage labels), and
  the old answer must not change under existing callers.

**Why:** The brief asks that existing behaviour never surprises anyone.
A test pins the exact key set of the default response.

**Changed in review round two (the plan's default).** Keeping "every
registered cloud" for a plan with no provider did surprise people once
Shadeform existed. Before Phase 117 the only other cloud was GCP, whose
capacity reads `unknown` and ranks below Lambda's `available`, so a
no-provider deploy stayed on Lambda in practice. Shadeform reports
capacity and is often cheaper, so the plan's first machine, and so the
deploy, moved there: scratch-only, logged in as another user, billed to
a separate prepaid wallet, while `default_provider` still said Lambda.
The brief names `POST /models/plan` beside `GET /launch-options` in the
same sentence. Connected instances on every cloud are still considered
(their catalogs are still read), because reusing a running box moves no
spend anywhere.

### An unreadable cloud is named in `unavailable_providers`, and the request still succeeds

**Decided:** In `all` mode each cloud is read in its own task
(`asyncio.gather`), each bounded by `PLACEMENT_READ_TIMEOUT_SECONDS` (20).
A cloud that is not configured, raises `ProviderUnavailable`, raises any
other `ProviderError` or `LambdaAPIError`, or does not answer in time is
left out of the targets and put in `unavailable_providers: {provider:
reason}` with the provider's own sentence. The field is always present, so
`{}` means every registered cloud was read. `providers` lists the ones
that answered. If every cloud fails the answer is still 200, with no
targets and every cloud named.

An exception of an unexpected type is reported by its class name only.
Provider errors are written to be shown; an arbitrary exception's text is
not known to be free of request details.

This holds only if a provider RAISES when it cannot read its catalog. The
GCP adapter returned an empty catalog instead (Phase 87), which made a
GCP outage read as "answered, offers nothing" with `{}` here. The review
fix pass below made it raise.

**Alternatives:**
- Fail the whole request when one cloud is down (what the one-cloud route
  does, and still does). That would make the cross-cloud view least useful
  exactly when one cloud is out, which is the case it exists for.
- Return 503 when no cloud answers. The body would then lose the map that
  says why. One shape for every outcome is easier for an agent to read.
- Drop the unreadable cloud silently. That is an outage reported as empty
  capacity, which the hard rules forbid.

**Why:** "No targets on Shadeform" and "Shadeform could not be read" lead
to different actions. The second must never look like the first.

### Ranking: fit, then storage when asked, then price

**Decided:** `placement.rank_targets` orders rows by
1. model fit, when `model_id` is given;
2. persistent storage, when `persistent=true`: co-located with a
   filesystem that holds data, then an empty one, then `unknown`, then
   `scratch`;
3. hourly price, then provider, type and region for a stable order.
`ranking` in the response lists the rules actually applied.

Storage is a ranking rule only when asked for. The one-cloud route always
puts co-located targets first. The brief says "when requested" for the
cross-cloud one, and a caller who wants the cheapest GPU anywhere should
not get a Lambda row first because a filesystem happens to exist.

A row with fit verdict `no` stays in `targets`, ranked last, with the
verdict on it. It is not refused by anything, and a caller may know
something the estimate does not. The MCP docstring says that first place
is not a fit when the verdict says `no`.

Capacity is not a ranking rule here, because the brief's order does not
include it. Every row states its `capacity` (`available`, or `unknown` for
a cloud that does not report it).

### The fit verdict is the Phase 115 compiler's, run once over every type

**Decided:** With `model_id`, the route builds the same `HardwareOption`
list `/models/plan` builds and calls `compile_serving_plan` once, with the
default agent workload. Each row gets `fit: {verdict, context,
context_lowered_from}` from the candidate for its machine type. Three
small additions to `model_compiler.py` make that possible without copying
any arithmetic:
- `max_candidates=None` returns every candidate instead of the first 12;
- `fit_rank(candidate)` is the verdict-then-context ordering, now shared
  by the compiler's own ranking and by `placement.py`;
- `HardwareOption.storage` and `PlanRequest.prefer_persistent` carry the
  storage label and preference. Both default to off, and a candidate has a
  `storage` key only when the caller set one.

A test asserts that the verdict on every launch-options row equals the
verdict `/models/plan` gives the same type.

A machine with no GPU is not sized by the compiler. Its row carries
`fit: null` and sorts after every judged row.

**Alternative:** a lighter "does the VRAM cover the weights" check in the
route. It would disagree with the plan for the same model (KV cache,
tensor parallelism, quantization), and two answers to one question is how
a launch ends up on a machine the deploy then refuses.

### Refused targets are returned apart from the ranked ones

**Decided:** A row that `policy.yaml` refuses (judged in that row's own
region, for the caller's role), that the spend limit refuses, or that the
engine cannot load is moved out of `targets` into `blocked_targets`, with
`blocked` giving every reason. In a plan, the candidate keeps its place in
`candidates` with `blocked` set, which the compiler already never chooses.

**Alternative:** keep refused rows in `targets` with a flag and sort them
last. If every row is refused, the first target is then a refused one, and
"copy the first target" picks it.

### The spend check in planning compares the price with the limit alone

**Decided:** `orchestrator.price_over_budget(price_cents, created_by)`
returns a reason when a machine's own hourly price exceeds the account's
limit or the calling key's ceiling. It does not add what is already
running. The response says so in `budget_note`. The limit itself now comes
from one method, `hourly_budget_cents()`, which `_guard_capacity` also
calls.

**Alternatives:**
- Compute the real headroom. The guard does that by listing every cloud
  live with `fresh=True`, bypassing caches. Doing it on a read route costs
  provider calls on every poll, and when a cloud cannot be listed the
  headroom is unknown, which the row could only show as a guess.
- No budget check. Then the cheapest fitting machine can be one that can
  never launch.

**Why:** The check is one-sided and says so. A reason is certain: that
launch is refused even on an empty account. No reason only means the
price alone does not rule it out. `request_launch` remains the only place
a launch is admitted.

On `/models/plan` this check runs only with `provider: "all"`. Without it
the plan is what Phase 115 shipped, where the spend limit is met at
deploy.

### Storage labels: `persistent`, `scratch`, and `unknown` for GCP

**Decided:** Every cross-cloud row says `storage`:
- `persistent`: the row names a filesystem in its region (Lambda);
- `scratch`: nothing persistent can attach there. That is a Lambda region
  with no filesystem, or any Shadeform target (`filesystem_supported` is
  false);
- `unknown`: the cloud has volumes this list cannot show (GCP, by the
  Phase 112 decision that a target row cannot state a disk's used bytes).
`storage_notes` explains the label per cloud. A row without a filesystem
carries `filesystem_bytes_used: null` in this mode. The one-cloud rows
keep their `0`, because that shape is not this phase's to change.

**Alternative:** label GCP rows `scratch`. A GCP launch can attach a data
volume, so that would be a wrong value standing in for "not looked at".

In a plan a candidate is a machine type, not a type in one region. It is
`persistent` when a Lambda filesystem lives in at least one region the
type can launch in and policy allows. If the Lambda filesystems cannot be
listed, Lambda candidates get no label and a warning says so.

### Two changes that reach beyond `provider=all`

1. `_launch_options` (the plan's catalog candidates) claimed capacity
   knowledge with `provider == "lambda"`. It now reads
   `spec.reports_capacity`. Lambda and GCP answer as before. Shadeform
   reports capacity, so a Shadeform type with none anywhere is now
   capacity `none` instead of `unknown`, and a plan can no longer choose
   it. This affects every plan, including one with no provider.
2. `_catalog_specs` reads the catalogs in parallel instead of one after
   another. The result and its order are unchanged. Only the `all` plan
   passes a timeout.

### Not done in this stage

- The dashboard does not use `provider=all`. No dashboard file changed.
- GCP volumes are still not part of any target row.
- Prices are compared across clouds as listed. A GCP price is a dated
  list price for one region and is labelled (`price_basis`), but it is
  still sorted against live prices from the other clouds.
- `/launch-options?model_id=` always uses the default agent workload.
  `/models/plan` takes the others.

## 2026-12-10 — Phase 117: opt-in scale-from-zero model aliases (autowake)

An autowake alias is a model name that launches its own GPU when a chat
request asks for it and nothing serves it, and goes back to costing
nothing when the machine has been idle for its timeout. The rules and the
state machine are in the new `backend/app/autowake.py`, the table and its
guarded updates in `db.py`, the wiring and three routes in `main.py`, and
one hook in `Gateway.plan`. No dashboard file and no MCP tool changed.

This is the first thing in Manifold that lets an API request cause
spend, so every choice below leans the same way: when in doubt, nothing
is launched and the caller is told why.

### Off by default, and only a literal `true` switches it on

**Decided:** `config.yaml` `gateway.autowake_enabled: false`, parsed as
`gateway.get("autowake_enabled", False) is True`. "Literal" means a value
YAML loads as the boolean true: PyYAML follows YAML 1.1, so an unquoted
`yes` or `on` counts too (the docs said otherwise until review round two;
they now say so). A quoted string never does. The switch is checked
in two places: in `Autowake.route` before a wake is started, and again in
`Autowake._launch` immediately before the deploy call. With it off, a
request for a sleeping alias gets a `503` with code `autowake_disabled`
and no `Retry-After`. Aliases can still be saved and listed while it is
off.

**Alternatives:**
- `bool(value)`. Then `autowake_enabled: "false"` (a quoted string, an
  easy YAML slip) switches unattended launches ON.
- A Settings toggle in SQLite. The switch would then be one API call
  away from any admin token. A config.yaml edit plus a restart is slower
  on purpose.
- Refuse to save aliases while it is off. Configuring is harmless and
  lets an operator prepare before the owner flips the switch.

**Why:** A switch that allows unattended spend must not be flipped by a
typo, and the check at the last step means a wake that was approved
before a restart with the switch off still launches nothing.

### Everything a launch needs is pinned at save time; nothing is defaulted at wake time

**Decided:** `validate_alias` refuses an alias unless it carries `name`,
`model_id`, `provider`, `instance_type`, `region`, `max_active_seconds`
and `idle_timeout_seconds`. `region` is required because
`request_launch` needs one and choosing "wherever has capacity" at wake
time is exactly the kind of decision this feature must not make alone.
Optional, and stored explicitly: `filesystem` (`""` = scratch only),
`max_lifetime_seconds` (`null` = none; needed where policy.yaml sets
`require_max_lifetime`), `require_approval`, and `options` (the serving
choices of `POST /models/deploy`). `provider` must be one registered
cloud; `all` is refused. The two time bounds are rejected when out of
range, not clamped, although `request_launch` clamps an idle timeout:
the number stored must be the number that applies. `options` may not
carry `allow_remote_code`: an unattended wake does not get to opt into
running a model repo's own Python.

Saving checks nothing against the cloud. The catalog, capacity, policy
and budget are judged when the alias wakes, because that is when the
answer is true.

### A wake is `_deploy`, the body of `POST /models/deploy`

**Decided:** The deploy route's body moved into `_deploy(req, principal,
*, allow_fallback_types=True)`; the route is now one line that calls it
with `current_principal()`. A wake builds a `ModelDeployRequest` from the
alias row (`auto_launch=True`) and calls the same function. `autowake.py`
contains no launch call: it is handed `deploy(alias, wake_id)` and knows
only `WakeRefused`.

So a wake passes, in order: the planner (fit, catalog, the planner's own
policy check), `orchestrator.guard_remote_code`, then
`orchestrator.request_launch` with all of its guards (policy.yaml, the
hourly spend limit, the per-key ceiling, the concurrency limit, region
and filesystem checks), then the task queue's own checks. It leaves the
same `model_deploy` audit row and run capsule as a deploy made by hand.

**Alternative:** a second, smaller launch path inside autowake. Shorter,
and the first place a guard would be forgotten.

**Why:** "Goes through every guard" is only believable if there is one
path. The existing deploy tests pass unmodified over the refactor.

### `request_launch(allow_fallback_types=False)` for a pinned type

**Decided:** `request_launch` gained `allow_fallback_types` (default
`True`, so every existing caller is unchanged). A wake passes `False`:
`launch.fallback_instance_types` from config.yaml is not tried.

**Why:** The operator pinned one machine and, where there is an approval
gate, a person approved that machine's price. A fallback type would
launch something else under the same approval, and the serving plan was
compiled for the pinned type. When the pinned type has no capacity the
wake fails and says so.

### A wake is judged under the limits of whoever saved the alias

**Decided:** The launch's `created_by` is the alias's `created_by` (the
principal who last saved it), not the principal whose request woke it.
The planner's own policy check is judged for the same principal (review
round two: it used to read the request's principal, so the same wake was
refused or not depending on who asked, and a refusal then answered every
caller for the cooldown).
The requester is recorded as `woken_by` and in the `autowake_wake` audit
row. If the saver's key has since been revoked, the wake is refused
(`creator_revoked`) until a current operator saves the alias again. This
is checked when the wake begins and again right before the launch, so a
key revoked while an approval card waits does not get a launch made in
its name once someone approves (review fix pass below).

**Alternatives:**
- Attribute to the requester. Most gateway traffic arrives with the
  proxy key, which has no role and no ceiling, so role policy and the
  per-key spend ceiling would bind almost nothing.
- Check both. `request_launch` takes one principal; calling it twice is
  not a guard.

**Why:** This is the chain attribution Manifold already uses for
capacity watches and auto-managed jobs: the standing instruction's
author is who the spend is attributed to. It is a trade: an operator
with a low ceiling can wake an alias saved by someone with a higher one.
That is what sharing an alias means, and saving one needs the operator
role.

### The approval gate is the existing launch gate, and a wake waits on it

**Decided:** Before this phase the approval gate lived only in the
Autopilot loop (`preferences.approvals.launch_gpu`, default on);
`request_launch` itself has no gate. A wake is an unattended launch like
an Autopilot one, so it reads the same preference. When launches are
gated, or the alias sets `require_approval: true`, the wake creates a row
in the existing `approvals` table (`run_id` `autowake:<alias>`, action
`launch_gpu`), sends the existing `approval_requested` notification, and
launches NOTHING. It shows up in `GET /approvals/pending` and is decided
through the existing `POST /approvals/{id}`. The reconciler launches on
approval, and treats a denial, an expiry (the existing
`autopilot.approval_timeout_seconds`) or a vanished approval row as a
refusal. `require_approval` on an alias can only add a gate.

**Consequence worth knowing:** with stock settings every wake needs a
human Approve. An owner who wants hands-off scale-from-zero must switch
the launch gate off in Settings (an admin action), which also ungates
Autopilot launches. A separate preference for autowake was not added in
this stage.

**Alternative:** put the gate inside `request_launch`. That would gate
every launch, including the human clicking Launch, and change behaviour
for every existing caller.

### Single flight is one guarded UPDATE, and the state lives in the database

**Decided:** `autowake_aliases` holds the configuration and the state
(`sleeping | waking | awake`, `wake_id`, `approval_id`, `launch_id`,
`task_id`, `instance_id`, timestamps, the last refusal).
`db.claim_autowake_wake` is `UPDATE ... SET state='waking', wake_id=?
WHERE name=? AND state='sleeping' AND launch_id IS NULL`. Whoever gets
rowcount 1 owns the wake. Every later write carries `WHERE wake_id IS ?`,
so a stale writer cannot move a row that has gone on to another wake.
The launch itself runs in a task owned by `Autowake`, never inside the
request: a client hanging up cannot cancel it between "launch admitted"
and "launch recorded". Requests that arrive during the guard check wait
on that same task (up to `DECISION_WAIT_SECONDS`, 15) so the refusal
reaches the callers that caused it.

**Restart mid-wake:**
- Row has `launch_id`: the reconciler follows the launch (which
  `resume_pending_launches` already picks up) and the task. No new
  launch. A launch whose create call was in flight when the backend
  stopped is recorded as a create with an unknown outcome, which holds
  the alias until the sweep settles it (review round three; it used to
  read "interrupted before an instance was created", and the alias woke
  a second machine).
- Row is `waking` with an `approval_id`: the same card is still pending.
- Row is `waking` with neither, and nothing in flight in this process:
  the backend stopped between claiming and recording. The wake id is
  written into the launch's `purpose` (`[wake <id>]`), so the reconciler
  looks for that launch. Found: it is adopted, with whatever task is
  bound to it. Not found: nothing was launched, and the alias sleeps.

**Alternatives:**
- An in-memory lock. Correct until the first restart.
- A new `launches.autowake_wake_id` column instead of the purpose tag.
  Cleaner to query, but it threads a new argument through
  `request_launch` and `create_launch` for a window a few statements
  wide. The tag is a random 12 hex characters.

### A refusal is remembered, answered from the row, and not retried for a cooldown

**Decided:** A refused wake (planner, guard, denied or expired approval,
failed launch, unexpected error) puts the alias back to `sleeping` with
`last_refusal`, `last_refusal_code` and `last_refusal_at`. For
`gateway.autowake_refusal_cooldown_seconds` (default 300, floor 30)
requests are answered with that stored refusal and no guard is asked.
The response is `503`, code `autowake_refused`, with the guard's own
sentence. `Retry-After` is sent only for refusals that can clear by
themselves (budget, concurrency, provider, failed launch). A pinned type
whose catalog could not be read is a `provider` refusal carrying the
outage's own reason, not a `plan` one (review round two). An unexpected
exception is recorded by class name only, never its message.

**Why 503 and not the guard's own status:** to the client this is a
model that is not available. A `403` from a policy rule would read as
"your key is wrong" in every SDK.

### A machine that is up without a working model server blocks a re-wake

**Decided:** If the instance is active but the serving task is missing
or has ended, the alias goes to `sleeping` with the reason and KEEPS its
`launch_id`. The claim requires `launch_id IS NULL`, so no new machine
is launched while that one is up. The reconciler clears the id when the
launch is no longer live. Autowake does not terminate the machine: the
standard idle reaper does, after the pinned idle timeout.

**Alternative:** clear the launch and let the next request wake again. A
model that crashes on load would then stack one machine per cooldown up
to the concurrency limit.

The same rule covers a launch that ended `failed` with its machine
possibly still up (review fix pass below): refusal code
`launch_failed_instance_up`, launch id kept until the reconcile sweep
records the machine gone.

### Going back to sleep adds no termination path

**Decided:** The launch carries the alias's `idle_timeout_seconds` and
`max_active_seconds`, so the dispatcher's existing idle and ceiling
verdicts apply (rescue first, a loading server counts as activity, a
gateway request resets the clock). Autowake only observes: when the
launch is no longer live the reconciler sets the alias to `sleeping`
(audit `autowake_sleep`). There is no terminate call in `autowake.py`.
Deleting an alias does not terminate its machine either; the response
names it in `left_running`.

### The 503 while waking

**Decided:** `503`, `Retry-After: 30`, and the status inside the error
object under `autowake`, for all three protocols: `{alias, state:
"waking", stage, instance_id, eta_note}`. OpenAI and Responses clients
get `{"error": {"message", "type": "api_error", "code": "model_waking",
"autowake": {...}}}`; Anthropic clients get `{"type": "error", "error":
{"type": "overloaded_error", "message", "autowake": {...}},
"request_id"}`. `RouteError` gained `extra`, a dict merged into the error
object, for this.

`stage` has a third value the brief did not list, `awaiting_approval`,
because "provisioning" would be untrue while nothing is being
provisioned. `instance_id` is null until the cloud has named the
instance. `eta_note` says what the wait depends on and never names a
duration: Manifold measures none of these in advance.

`gateway.autowake_wait_seconds` (default 0, capped at 45 in the loader)
holds a request open only in stage `loading_model`. A boot is never
held.

### Smaller choices

- **Only chat requests wake.** `Gateway.plan` takes `wake=True` from
  `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. Embeddings
  and token counting get "asleep" and start nothing. `GET /v1/models`
  does not list sleeping aliases: tools that enumerate models and probe
  each one would start machines.
- **A served name still wins.** The hook runs only when rules 1 and 2
  (instance id, served name) do not match. If something already serves
  the pinned `model_id`, a sleeping alias routes to it and launches
  nothing.
- **Names cannot collide.** `POST /gateway/autowake-aliases` refuses a
  name that is a plain alias; `PUT /gateway/aliases` refuses one that is
  an autowake alias. A plain alias that lists an autowake alias as a
  target does not wake it.
- **Roles.** `GET` is viewer; `POST` and `DELETE` are operator, the same
  bar as `POST /instances`, since an alias can cause exactly a launch an
  operator could request directly. Saves and deletes are audited
  (`autowake_alias_saved`, `autowake_alias_deleted`).
- **A live alias cannot be rewritten** (409). The configuration a wake
  was admitted under is not changed underneath it.

### Known gaps

- Nothing here was run against a real cloud or a real model server.
- An abandoned wake still costs one boot plus one idle timeout.
- A launch that is admitted and then loses its alias (deleted mid-wake)
  continues as an ordinary instance. It is audited
  (`autowake_orphaned_launch`), not stopped.
- If the backend dies in the few statements between the launch being
  admitted and the serving task being queued, recovery adopts the launch
  with no task. The alias then reports the machine as up without a model
  server and waits for the idle reaper. It does not queue the task
  again.
- Approval cards for a wake have no `run_goal` (they belong to no
  Autopilot run). The dashboard was not checked for how it renders one.
- No dashboard page and no MCP tool manage autowake aliases yet.

## 2026-12-10 — Phase 117: review fix pass (refused keys, key fragments, GCP catalog outages, failed wakes)

Fixes for the defects the Phase 117 review confirmed. Each one has a
regression test that fails without it (checked by reverting the fix).

### A refused Shadeform key blocks conclusions, like an outage

**Decided:** a 401 or 403 from Shadeform raises `ProviderAuthRefused`, a
new subclass of `ProviderUnreachable` in `base.py`. Plain
`ProviderUnavailable` now means only "not set up" (no key).
`POST /settings/shadeform-key` catches the new class first and still
answers 400 "did not accept this key", not 502.

**Why:** the reconcile sweep reads plain `ProviderUnavailable` as "this
provider runs nothing of ours". That is true with no key. It is false for
a key that worked and was then revoked or rotated, which the "every key
is an admin key" note above invites. Revoking a key stops no machine. An
adopted Shadeform box (no launch row: a lost database, a second install
on the same account, a late unconfirmed create) was reaped on the next
sweep, its host-key pin forgotten, an audit row said it "is no longer
running", and `instance_known_gone` let the dispatcher fail a detached
task on it. Test: `test_a_revoked_key_does_not_write_off_an_adopted_box`.

**Cost:** while a configured Shadeform key is refused, no ADOPTED
connection on any cloud can be reaped, because a box with no launch row
waits for every provider to answer or be not set up. A Shadeform outage
already had the same cost. Launch rows are unaffected: each waits only on
its own provider. Fixing the key, or removing it from `.env`, resumes
reaping.

**Alternatives:**
- Decide it in the orchestrator: a provider whose `unconfigured_reason()`
  is None never reads as unusable. Rejected for now: GCP reports an
  expired login as plain `ProviderUnavailable` with a project id set, so
  the rule would also change GCP's sweep behaviour, in the direction the
  `_may_conclude` docstring records as a bug already shipped once. That
  deserves its own decision.
- Record which provider an adopted connection came from, so it waits only
  on its own cloud. The right long-term fix, and larger than a repair.

**Not changed:** GCP's expired-login mapping has the same shape. It
predates this phase.

### The key is scrubbed before the error text is shortened

**Decided:** `_error_text` removes the key from the whole body first, then
collapses whitespace and cuts to 300 characters.

**Why:** cutting first left the front of a key that straddled the cut. A
fragment no longer matches the key, so the scrub let it through, into
exception messages and from there into launch rows, audit rows, HTTP
responses and the refused-create log line. Scrubbing first loses nothing:
a key wholly inside the window is removed either way. Test:
`test_a_key_that_straddles_the_cut_leaves_no_fragment`.

### A GCP catalog that cannot be read raises

**Decided:** `RealGCPProvider.list_instance_types` raises
`ProviderUnreachable`, with Google's own text (up to 300 characters),
when its one live call fails for any reason other than the two auth
failures `_run` already maps. It no longer returns `[]`. This reverses
Phase 87's "degrades to empty", and the test that pinned it was
rewritten.

**Why:** a configured project always yields one spec per shelf entry, so
`[]` only ever meant "the read failed". `provider=all` (launch options and
the plan) trusted it and listed GCP among the clouds that answered, with
no targets and `unavailable_providers: {}`: an outage shown as empty
capacity, which is what that field exists to prevent. Test:
`test_a_real_gcp_whose_catalog_read_fails_is_named_not_empty`.

**Who else sees it:** every other caller already handles a catalog that
raises. `/instance-types` and the one-cloud `/launch-options` answer 503
with the reason instead of an empty list; a launch says 503 instead of
"Unknown instance type ... Valid types: " with nothing after it; capacity
checks and the advisory estimate read "unknown". `launch_cluster` read
the catalog directly and would have let the exception out as a 500; it
now goes through `_catalog_of`, like `request_launch`.

**Alternative:** have placement treat an empty catalog from a configured
cloud as unreadable. Rejected: it fixes one reader and leaves the adapter
saying something false to every other one.

### A failed wake whose machine may still be up keeps the alias's launch

**Decided:** `autowake.machine_may_be_up(launch)` is true for a launch
that is `failed`, has an instance id, and has neither `terminated_at` nor
`resolved_at`. In every state (`waking`, `awake`, `sleeping`) such a
launch puts the alias to `sleeping` with refusal code
`launch_failed_instance_up`, keeps `launch_id`, and names the instance.
The claim needs `launch_id IS NULL`, so no second machine is launched.
The id is released once the reconcile sweep stamps `terminated_at` (stop
observed) or `resolved_at` (found missing). The code is not transient, so
the 503 carries no `Retry-After`.

**Why:** a boot timeout, a provisioning timeout, an `unhealthy` boot and a
Shadeform `error` all fail the launch WITHOUT terminating the box. The
alias cleared its launch under the transient code `launch_failed`, so
after each cooldown the next request launched another machine while the
first still billed, up to the concurrency limit: the stacking the
stranded rule above exists to prevent. Tests:
`test_a_failed_boot_that_left_its_machine_up_is_not_woken_around` (end to
end through the orchestrator and the mock cloud) and
`test_a_failed_launch_whose_machine_may_be_up_blocks_a_rewake` (the pure
state machine).

**Only `failed`:** a `terminated` row always carries `terminated_at`. A
failed launch that never got an instance releases the alias at once only
when its create was definitely refused. "Never got an instance id" is not
"nothing was started": a create whose reply was lost may have started a
machine (review round two, `launch_outcome_unknown`).

**Known cost:** nothing in Manifold stops a box stuck in `booting` or
`unhealthy` (the idle reaper walks connections, and such a box has none).
Until a person terminates it the alias stays refused, and the refusal
says why.

### Smaller fixes from the same review

- **Revoked creator, approval path.** `_launch` asks `_creator_problem`
  again right before the deploy. A key revoked while its alias's approval
  card waited used to get a launch made in its name once someone
  approved. Test:
  `test_a_creator_revoked_while_the_wake_awaits_approval_launches_nothing`.
- **A region a Shadeform type is never sold in** is a `ProviderError`
  that names where it is sold, not a `ProviderCapacityError`. The catalog
  lists every region a type is sold in, available or not (the fixture
  copy of the live catalog has 31 unavailable entries), so a missing
  region is a typo, not a stockout. Before, the launch backed off through
  every retry and ended "No capacity after N attempts", and a parked job
  waited for stock that could never appear. Three existing tests used
  `massedcompute:kansascity-usa-2`, which the A6000 row does not list;
  they now use `kansascity-usa-1`, which it lists as out of stock, so they
  still test what they meant to. This leans on the documented catalog
  shape, which joins the first-live-launch list.
- **A provider refusal no route translated** (Shadeform will not delete a
  box that is still `creating`) reached `DELETE /instances` as a bare
  500. A `ProviderError` exception handler now answers 503 for
  `ProviderUnavailable` and 502 otherwise, with the provider's own
  sentence. Test:
  `test_a_delete_shadeform_refuses_reaches_the_caller_in_its_words`.
- **The reported login user is checked.** Shadeform's `ssh_user` is
  passed on only when it is a POSIX login name, and
  `write_ssh_config_block` refuses a user, host or instance id that is not
  one plain token (the route answers 502 and writes nothing). A newline
  in the user wrote a `ProxyCommand` line into `~/.ssh/config`. Local
  paths are not checked: the default data directory has a space in it.
- **The default plan's timeout message.** `_catalog_specs` formatted its
  `timeout` when a provider raised its own `TimeoutError` with no bound
  set, so `None` became a `TypeError` and the whole plan a 500. With no
  bound, the provider's own text is reported.
- **The all-clouds plan bounds the Lambda filesystem read** with
  `PLACEMENT_READ_TIMEOUT_SECONDS`, like the catalog reads. A stall
  becomes the existing storage warning.

### Found and not fixed here

- An unconfirmed Shadeform create is matched by name alone. A launch with
  an explicit name that collides with an older running Manifold instance
  can bind to the old machine. (Fixed in review round two: every create's
  name is unique.)
- An alias whose type or region policy.yaml forbids is accepted at save
  time; each wake then asks a person to approve a launch that cannot pass.
- A stranded alias (and now a failed-but-up one) reports `state:
  sleeping` while its machine may bill. The refusal says so in words and
  `instance_id` is set, but the state field reads as the calm value.
- `orchestrator.terminate` closes the managed connection and forgets the
  pin before the provider call, so a refused delete leaves a live box
  disconnected until the adoption sweep re-dials it.
- `orchestrator.terminate` sends a box with no launch row (an adopted
  one) to the `lambda` provider whatever cloud it runs on.

## 2026-12-10 — Phase 117: review fix pass, round two (unknown creates, names, defaults, scratch-only)

Fixes for the defects the second Phase 117 review confirmed. Each has a
regression test that fails without it (checked by undoing the fix and
running the test, then restoring it).

### A create whose outcome is unknown is not "nothing was started"

**Decided:** the launch pipeline sorts every create failure into one of
two kinds.

- Definitely nothing started: a `ProviderCapacityError`, any other
  `ProviderError` (the adapters raise these only before or instead of a
  create), a Lambda answer under 500, and `httpx.ConnectError` /
  `ConnectTimeout` (nothing was sent). As before.
- Outcome unknown: `ProviderCreateUnconfirmed` (new, in `base.py`; the
  Shadeform adapter raises it when its create did not confirm and the
  follow-up listing failed too), a Lambda 5xx, and any exception no
  adapter classified (a read timeout, a reply that is not JSON). The
  launch is `failed` with no instance id, as before, but now carries
  `create_unconfirmed_at` and `create_unconfirmed_name` (two new launch
  columns) and an error that says a machine may exist and what Manifold
  will do about it. Only the exception's class name is recorded. (Round
  three: the pair is written before every create call and cleared when
  its answer is known, so a restart mid-call is caught too; and the
  Shadeform adapter raises `ProviderCreateUnconfirmed` whenever the
  listing does not show the machine.)

The reconcile sweep settles such a row once its own provider has been
listed (`_settle_unconfirmed_create`). Exactly one live machine on that
provider with the recorded name and no launch row: it is bound to the
launch (instance id, the type it reports, its rate, and the time of the
create call as `launched_at`, the earliest it can have started billing),
and the existing orphan rule repairs the row to `active` once the machine
is up. None after `UNCONFIRMED_CREATE_GRACE_SECONDS` (300) from the call:
`resolved_at` is stamped, meaning nothing was started. More than one:
nothing is written. (Round three: nor when another launch's create under
the same name may have made it, and a machine found already stopped is
bound with a bounded cost. Round four: on GCP, where the instance id is
the instance name, a launch row that ended before the create was sent no
longer counts as holding a running machine of that name.)

`autowake.machine_may_be_up` is true for an unsettled unconfirmed create.
The alias keeps its launch id and answers `launch_outcome_unknown` (not
transient, so no `Retry-After`) until the sweep settles it; once a
machine is bound, the alias is held by that machine like any other
failed-but-up launch, and names it.

**Why:** the review reproduced it end to end. Lambda created the box, the
reply was lost (`httpx.ReadTimeout`, which the Lambda client does not
catch), the launch read "internal error" with no instance id, the alias
cleared its launch under the transient `launch_failed`, and after the
cooldown the next request launched a second machine while the first
booted and billed, up to the concurrency limit. The Shadeform message
even said "Check ... before launching again" while the alias relaunched
on its own. Binding also fixes what happened to the lost machine outside
autowake: it was adopted as "launched outside Manifold", with keep-alive
on, no idle reaping and no cost.

**Alternatives:**
- Keep the alias blocked until a person deletes and saves it again. Safe,
  but every lost reply would need a person, including the common case
  where nothing was created.
- Release after a fixed time without looking. A machine that did start
  would then be stacked on after the timer.
- Match the lost machine by anything but name. The only thing Manifold
  chose before the create was the name. Lambda reports no creation time
  (its adapter fills in "now"), so a time window cannot help.

**Tests:** `test_a_create_whose_reply_was_lost_is_not_nothing_started`,
`test_an_unconfirmed_create_that_made_nothing_is_settled_after_a_grace`,
`test_only_a_create_that_may_have_reached_the_cloud_is_unknown`,
`test_a_create_with_a_lost_reply_does_not_stack_a_second_machine`,
`test_a_launch_whose_create_outcome_is_unknown_blocks_a_rewake`,
`test_an_unconfirmed_shadeform_create_is_recorded_and_settled`.

### Shadeform names: made to fit, and unique per create

**Decided:** `instance_name()` in the Shadeform adapter replaces every
character outside `[A-Za-z0-9_-]` with a dash, cuts the name to 41
characters, and adds a dash and 8 random hex characters. `plan_launch`
no longer refuses a name. The launch row keeps the caller's name; the
instance on Shadeform (and its card) carries the derived one.

**Why:** two confirmed defects with one cause.
- `/models/deploy` and every autowake wake name the launch
  `serve-<model>`. Most model ids have a dot (Llama-3.1, Qwen2.5, v0.3),
  which Shadeform's rule does not allow, so the launch was admitted with
  202 and then failed "Rename the launch" to a caller with no name field.
  An alias for such a model failed once per cooldown, forever.
- The unconfirmed-create lookup matches by name, and every deploy of one
  model sent the same one, so it could bind the launch to an older
  running machine and leave the new one untracked. With a name no other
  create has sent, it can only find its own machine.

**Alternative:** generate a portable name in `_deploy`. That fixes only
generated names, and keeps the collision for a user who reuses a name.

**Tests:** `test_every_name_is_made_to_fit_and_unique`,
`test_a_dotted_name_launches_under_a_fitting_unique_name`,
`test_a_dotted_model_deploys_on_shadeform`, and the older-box case in
`test_an_unconfirmed_create_is_checked_before_anyone_retries`.

### A plan or deploy with no provider uses the default provider

See the changed entry under cross-cloud placement above. Implemented in
`_plan`: new machines come from `[provider]`, every registered cloud for
`all`, or `orchestrator.resolve_provider(None)` otherwise (a stored
default that is no longer registered is refused as a launch would refuse
it). Catalogs for connected instances are still read from every cloud.
Test: `test_a_plan_or_deploy_without_a_provider_stays_on_the_default`.

### The planner judges policy for the principal the launch is attributed to

**Decided:** `_policy_block`, `_launch_options`, `_auto_launch_region` and
`_plan` take the principal; `_deploy` passes its own (for a wake, the
alias's saver). With none given they still read the request's.

**Why:** the planner read `current_principal()`, which inside a wake is
whoever's request started it (or the reconciler's, after an approval).
An alias the owner saved for a type the operator role may not launch was
refused with code `plan` when an operator asked, and that stored refusal
then answered the owner too for the whole cooldown. The opposite case
passed the planner and was caught only by `request_launch`. Now both
checks judge the same role. Tests:
`test_a_wake_the_saver_may_make_is_not_refused_for_the_asker`,
`test_a_wake_is_judged_under_the_savers_role_whoever_asks`.

### Scratch-only clouds refuse auto-manage and auto-launch watches up front

**Decided:** `POST /tasks` with `auto_manage` on a provider whose
`filesystem_supported` is false answers 422, and `POST /watches` with
`auto_launch` there answers 400, each saying why. A notify-only watch on
Shadeform is still accepted.

**Why:** an auto-managed job requires a filesystem (it syncs outputs there
before it terminates the box) and an auto-launch watch attaches one, and
Shadeform refuses every launch that names a filesystem. Both were
accepted, then the job failed at launch, or parked with a notification
promising it would "launch, run, and terminate on its own when capacity
appears", and the watch announced "Auto-launching" and was always turned
away. Those promises were false fields.

**Alternative:** let auto-manage run on scratch. Its last steps (sync to
the persistent filesystem, then terminate) have nothing to sync to; that
is a design change, not a repair.

Test: `test_auto_manage_and_auto_launch_watches_are_refused_on_shadeform`.

### The provisioning gate waits for the marker on Shadeform

**Decided:** `CloudProvider.boot_script_via_cloud_init` (True by default,
False on Shadeform). Where it is False, `provisioning_signal` never
answers `incomplete`: only Manifold's init marker promotes the launch,
and a marker that never appears runs into the provisioning budget and
fails the launch, leaving the box alone. The dispatcher's bootstrap step
asks the same way.

**Why:** the fallback "cloud-init finished but our marker is absent:
promote with a warning" assumes cloud-init ran our script. On Shadeform
the script runs from Shadeform's own startup service, and the image's
cloud-init writes `boot-finished` on its own schedule. A Shadeform box
was promoted to `active` on the first tick SSH answered, while the
script might still be installing the driver, and a script that died at
its first `chown` (wrong login user) gave an active box, not the "safe
failure" the boot script's docstring and the entry above promised. The
docstring now says what happens on each kind of cloud. Tests:
`test_where_cloud_init_does_not_run_the_script_only_the_marker_counts`,
`test_where_cloud_init_does_not_run_the_script_a_missing_marker_fails`.

### One unanswered read during the boot wait is one more poll

**Decided:** `_wait_until_active` catches `ProviderUnreachable` from
`get_instance`, logs it, and polls again inside the same boot timeout.
If the timeout passes while reads keep failing, the launch fails with
the usual "it may still be running and billing" and the last read's
reason. (Round four: the boot timeout is time on the clock since the
wait began, whatever the reads and pauses in it took.)

**Why:** "nothing was read, conclude nothing" is that class's contract.
One 502 used to reach `_run_launch`'s catch-all, which marked the launch
failed ("internal error") while the box kept booting with nobody waiting
for it, and dropped it from the guard's floor for an unlistable provider.
Shadeform raises this on every transient error and boots can take an
hour. Test: `test_one_unanswered_read_during_boot_does_not_fail_the_launch`.

### Smaller fixes from the same review

- **A catalog that cannot be read is an outage, not a typo.** A deploy
  with a pinned type whose provider's catalog could not be read answered
  422 "not in the readable catalogs" and dropped the reason. It answers
  503 with the provider's own sentence, and a wake maps that to the
  transient code `provider` (with `Retry-After`) instead of `plan`. Test:
  `test_a_pinned_type_whose_catalog_cannot_be_read_is_a_provider_refusal`.
- **The 45-second hold is wall-clock time.** `_hold` counted only its own
  pauses, and each look at the model servers can take seconds, so a hold
  could run past two minutes. It now stops at a deadline and bounds each
  look by the time left. Test:
  `test_hold_open_is_bounded_by_the_clock_not_by_its_pauses`.
- **The docs about the switch.** `autowake_enabled` accepts what YAML
  reads as true, unquoted `yes` and `on` included; the docs and the
  config comment now say so.
- **A held alias names the machine it was found to be held by** (the
  sleeping state learns the instance id once the sweep binds a lost
  create's machine).
- **`Dispatcher.stop()` cancels a task again until it is done.** Found
  while running the suite for this pass, not by the review:
  `tests/test_premerge_bridge.py` failed about one run in four (11 of 40)
  on the Phase 117 tree, and 2 of 40 at HEAD, with asgi_lifespan's 5
  second shutdown timeout. Timing showed `dispatcher.stop()` taking
  exactly 5 seconds, held by a dispatched task in the GPU preflight.
  Python 3.11's `asyncio.wait_for` (inside `ManagedConnection.run`)
  returns the result and drops a cancel that lands just as the command
  finishes (fixed in 3.12); the task then slept its 5 second poll. stop()
  now re-cancels every 0.1 s until the task ends. 0 of 30 after. Test:
  `test_stop_does_not_wait_out_a_task_that_lost_its_cancel`. Other
  callers of `conn.run` can lose a cancel the same way; only shutdown
  was changed here.

### Found and not fixed in round two

- `RealGCPProvider.launch_instance` maps a timeout waiting for the insert
  operation to a plain `ProviderError` ("GCE launch failed"), which reads
  as nothing started although the instance may exist. GCE refuses a
  second instance of the same name, which limits stacking, but GCE names
  must be lowercase and `serve-<model>` usually is not, so a deploy on
  GCP probably fails at create. Neither is new in Phase 117.
- `LambdaProvider.get_instance` turns every error into None, so a
  transient Lambda read during the boot wait reads as "instance no
  longer exists": the launch fails and an observed stop is stamped that
  nobody observed. Predates Phase 117.
- An unconfirmed create on Lambda is matched by name among machines with
  no launch row. A machine launched outside Manifold under the same name
  could be bound if ours never appeared; more than one match binds none.
- If startup adoption connects a lost create's machine before the first
  sweep binds it, the in-memory "launched outside Manifold" keep-alive
  default stays on for it until the next restart. Since round three this
  also covers a create cut off by a restart, which is recorded only after
  startup adoption has run.
- `db.tracked_live_launches` (the guard's floor for a provider it cannot
  list) does not count an unsettled unconfirmed create, which has no
  instance id.
- On Lambda and GCP the "setup did not complete" warning stays on a row
  even if the init marker appears later.
- A wake whose pinned type has no capacity in any region is refused by
  the planner as `plan` (no `Retry-After`), although stock can return.
- A wake pinned to a Shadeform region the type is never sold in fails at
  launch as the transient `launch_failed`, so it is retried each cooldown.
  A notify-only watch on such a region never fires.
- `GET /instances` (and MCP `list_instances`) drop every machine of a
  cloud that could not be listed, with no field saying that cloud was not
  read. Predates Phase 117; Shadeform is one more cloud it applies to.
- The GCP catalog wrapper puts Google's exception text (up to 300
  characters) into `ProviderUnreachable`, which can reach autowake's
  stored refusal and audit rows; autowake's own rule records unexpected
  exceptions by class name only.

## 2026-12-10 - Phase 117: review fix pass, round three (creates in flight, sibling launches, Shadeform names)

Fixes for the defects the third Phase 117 review confirmed, and four of
its smaller findings. Each has a regression test that fails without it
(checked by undoing the fix in a scratch copy of the tree and running
the test).

### A create is stamped before it is sent, so a restart cannot lose it

**Decided:** `_launch_with_retry` asks the cloud for the name this create
sends (`CloudProvider.create_name`, below), then writes
`create_unconfirmed_at` (now) and `create_unconfirmed_name` on the row
BEFORE the call. Every answer that settles the outcome clears both, in
the same UPDATE that records it: an instance id, a capacity refusal, any
other `ProviderError`, a Lambda answer under 500, a connection that never
opened. An unknown outcome keeps them, and `create_unconfirmed_at` is now
the time the call was made (it was the time it failed), the earliest a
machine from it can have started billing. On a `launching` or `retrying`
row the pair means "a create is in flight right now".

`resume_pending_launches` reads it. A launching/retrying row with no
instance id and the stamp set was cut off in the middle of its create
call by the restart (`uvicorn --reload` on a save, the desktop app
quitting, a crash). It is recorded as an unconfirmed create ("the backend
stopped while the create call was in flight") and the sweep settles it
like any other. Without the stamp the old message stands, and is now
true: the task died in a backoff pause or before its call.

**Why:** the review reproduced it. A restart during the create call
cancelled the launch task (`CancelledError` is not an `Exception`, so
round two's classifier never saw it), and the row was closed as
"interrupted by a backend restart before an instance was created;
relaunch it", with no marker. The machine the cloud did start was
adopted as launched outside Manifold (keep-alive on, no cost), and an
autowake alias settled under the transient `launch_failed` and woke a
second machine after the cooldown. That contradicted this phase's own
"a restart mid-wake launches no second machine".

**Alternatives:**
- Let shutdown wait for the create to answer. A lifespan shutdown has
  seconds, a GCE insert can take minutes, and a crash waits for nothing.
- A separate "create sent" pair of columns. The same facts as the
  existing pair, and two more columns to keep in step with it.

**Deliberate side effect:** `GET /launches/{id}` shows
`create_unconfirmed_at` while a create is in flight. That is what the
field says: a create was sent and its answer is not confirmed yet.

Tests: `test_a_restart_during_the_create_call_is_an_unknown_outcome`, and
the capacity case of
`test_only_a_create_that_may_have_reached_the_cloud_is_unknown` (each
known answer clears the stamp).

### A machine another launch's create may have made is never bound

**Decided:** before `_settle_unconfirmed_create` binds a machine (running
or stopped), it asks `db.open_creates_named` for any other launch row on
the same provider, under the same create name, with no instance id, that
is either in flight (launching/retrying, stamped) or an unsettled
unconfirmed create. If there is one, nothing is written (logged once) and
the row keeps saying a machine may exist. Several rows for one machine
are treated like several machines for one row.

**Why:** Lambda names repeat: `serve-<model>` for every deploy and every
wake, and any name a user reuses. "No launch row holds this instance id"
cannot see a sibling whose create has not answered yet, or a second
unconfirmed row. The review reproduced both:
- A retried deploy's machine was bound to the first launch while the
  retry's create was still in flight. Two rows for one machine: doubled
  spend, the guard's floor counting it twice, and later a false
  "terminated outside Manifold" on the first row.
- Of two unconfirmed rows of one name, the newer (list order is newest
  first) took the older one's machine: the wrong principal's ceiling was
  charged, and the creator's row was stamped "nothing was started", which
  releases an autowake alias to wake a second machine.

**Cost of the choice:** when two unconfirmed creates of one name leave
one machine, neither row takes it. The machine is adopted as launched
outside Manifold (no cost on either row), and both rows, and any alias
waiting on them, keep saying a machine may exist until it is gone. Wrong
attribution was worse: every field it wrote was false. On Shadeform this
cannot happen, since every create's name is unique.

Tests: `test_a_machine_a_sibling_create_may_have_made_is_never_bound`,
`test_two_unconfirmed_creates_of_one_name_leave_the_machine_unbound`.

### A lost create's machine that is already stopped is still found

**Decided:** the sweep also hands `_settle_unconfirmed_create` the
machines its listing shows stopped or stopping. With no running
candidate and exactly one stopped one, that machine is bound with
`resolved_at` (not `terminated_at`: the stop itself was not seen), so the
launch's cost is the bounded range spend.py gives a box nobody watched
stop. The "nothing was started" audit now says what it rests on: nothing
of that name was listed, running or stopped. (Round four: that range now
ends at `resolved_at` and is not cut to one boot window, and the audit
row names any machine of that name that was listed under another
launch's id.)

**Why:** the launch's own error tells the user to terminate the machine
in the cloud console. Doing that before any sweep saw it running settled
the row as "nothing was started" with no cost, although the machine ran
and billed. A machine that is gone from the listing altogether before
any sweep is still not seen, and the audit says so.

Test: `test_a_lost_creates_machine_stopped_before_any_sweep_saw_it_is_found`.

### Shadeform: the name is chosen before the create, and the boot script uses it

**Decided:** `CloudProvider.create_name(name)` (the name unchanged, by
default) is asked once per create, before the boot script is built.
Shadeform answers `instance_name(name)` and remembers it as issued; its
`launch_instance` sends an issued name unchanged, once, and still makes
any other name fitting and unique. The launch pipeline puts the answer
in the boot script as the tailscale hostname, sends it as the name, and
stamps it on the row.

**Why:** round two derived the name inside the adapter, after the boot
script was built with the launch's own name. In tailscale mode the box
joined the tailnet as `my-box` while Manifold dialed the instance's
reported name, `my-box-1cb8a27c`. Every tailscale launch on Shadeform
(every deploy and wake too, when tailscale is the default mode) got no
SSH: a failed launch over a billing box that the idle reaper and the
lifetime ceiling both skip because it is not connected. Round one sent a
fitting name unchanged, so the two had agreed. Side effect: on Shadeform
the hostname in the script is now always `[A-Za-z0-9_-]`.

**Alternative:** dial the launch's name in tailscale mode. One connection
mode would then read a different field, and the rule is that modes
differ only in the dial target, which is the instance's name.

Tests: `test_a_tailscale_launch_on_shadeform_dials_the_name_its_box_joined_as`,
`test_the_name_handed_out_before_the_create_is_the_name_sent`.

### Shadeform: an accepted or unanswered create is never "nothing was started"

**Decided:** two changes to the adapter's create.
- A 200 whose body is not JSON goes to the follow-up listing, like a 200
  with no id. It used to raise `ProviderUnreachable` straight out of the
  create, a plain `ProviderError`, which the pipeline records as
  "nothing was started", without ever looking at the listing.
- When the listing does not show the name, the adapter raises
  `ProviderCreateUnconfirmed` instead of "nothing appears to have been
  started. Launch again." A create the client gave up on after 30
  seconds may still be running on Shadeform's side, and a 5xx from a
  gateway says nothing about the request behind it, so a listing read a
  moment later proves nothing. The sweep keeps looking for the name for
  the grace period.

A listing that shows the machine still continues the launch with it.

**Cost:** a create that really started nothing now holds an autowake
alias for up to `UNCONFIRMED_CREATE_GRACE_SECONDS` (300) instead of
letting it retry at once, and the launch says a machine may exist.
Lambda's 5xx has had that treatment since round two.

Tests: the non-JSON and the "not listed yet" cases of
`test_an_unconfirmed_create_is_checked_before_anyone_retries`, and
`test_an_accepted_create_with_an_unreadable_answer_is_unknown` (end to
end over the real adapter).

### Smaller fixes from the same review

- **Failed reads count toward the boot timeout.** `_wait_until_active`
  adds the time a read that got no answer took (up to the client's own
  30 s on Shadeform) to its count. Counting only the pauses let a launch
  hold `booting`, and its concurrency slot, about four times
  `boot_timeout_seconds`; with no pause configured it never timed out.
  Test: `test_reads_that_time_out_count_toward_the_boot_timeout`.
  (Round four: reads that DO answer were still not counted. The wait now
  reads the clock instead of adding up its parts.)
- **`Dispatcher.stop()` leaves the secret env-file removal alone.** Round
  two made stop() cancel again every 0.1 s, which also aborted the
  `rm -f` of a job's 0600 secrets file in `_run_task`'s `finally` and
  left the file on the box. A task inside `_remove_secret_file` is not
  cancelled again; that step is bounded by the SSH command timeout,
  which is how long stop() waited for it before round two. Test:
  `test_stop_lets_the_secret_env_file_removal_finish`. (Round four: the
  DELIVERY of the file was outside that `finally`; it is inside now.)

### Found and not fixed in round three

- `terminate_cluster` cancels a node's launch task even while its create
  call is in flight, then marks the row `terminated` with no instance id.
  A machine that create made is not bound: the row keeps the stamp as the
  record, and nothing settles a terminated row. Predates Phase 117.
- When two unconfirmed creates of one name leave one machine, neither is
  bound (above), and the machine is adopted as launched outside Manifold
  until it is gone.
- A launch task cancelled by shutdown after the stamp but before its
  request left (inside the Shadeform adapter's catalog read or key
  registration) is recorded as an unconfirmed create, so it waits out
  the grace period before it is settled as nothing started.
- To confirm: Tailscale makes a hostname DNS-safe before it names the
  node. Case does not matter to DNS, but if it turns `_` into `-`, a
  tailscale launch whose name has an underscore (allowed on Shadeform,
  and passed through unchanged on Lambda and GCP) is dialed under a name
  the tailnet does not have. Not tested against a tailnet; the other
  clouds predate Phase 117.

## 2026-12-11 - Phase 117: review fix pass, round four (a reused GCP name, the audit's wording, small leaks)

One defect the fourth Phase 117 review confirmed in round three's repair,
and six smaller findings. Each fix has a regression test that fails
without it (checked by running the new tests against the code as it was
before this pass, and by undoing each rule on its own in a scratch copy
of the tree).

### On GCP an ended launch does not hold a later machine of the same name

**Decided:** `CloudProvider.instance_id_is_name` (False by default, True
on `RealGCPProvider`) says that the instance id Manifold keeps is the
instance name, which GCE takes again once its instance is deleted. Where
it is True, `_settle_unconfirmed_create` does not count a launch row as
holding a RUNNING machine if that row was seen to end at or before the
moment the unconfirmed create was sent. "Seen to end" is
`_seen_ended_by`: the row is `terminated` or `failed` and carries
`terminated_at` or `resolved_at`. The machine is then a candidate like
any machine with no launch row, and the rest of the rule is unchanged
(exactly one, and no other open create of that name, is bound).

`db.find_launch_by_instance` still returns the newest row with the id.
Rows made in the same second are now ordered by insertion (`rowid`), so
"newest" is exact; once the lost create's launch is bound it is
normally the newest, and every reader (the instances view, the idle
reaper, `terminate`) sees the machine as that launch's. Not always:
"newest" is by `created_at`, so a launch that was created BEFORE the
ended one and bound after it is not the newest (round five, below).

The orphan rule in `_reconcile_launches` ("a failed launch whose instance
is alive is repaired to active") now repairs only the newest row with the
instance id (`_is_newest_holder`). The older launch in this case can also
be one that failed with a machine (a boot timeout) and whose machine was
later found gone. Without the limit the sweep bound the new machine to
the new launch and, in the same pass, brought the old failed launch back
to `active` from it: two active rows for one machine. On Lambda and
Shadeform no two rows share an id, so nothing changes there.

**Why:** the review reproduced it. Launch `trainbox` on GCP, terminate
it, launch `trainbox` again, and restart the backend while the insert is
in flight (a save under `uvicorn --reload`, or quitting the app, during
the up to 180 seconds the adapter waits for the operation). Round three
records that as an unconfirmed create, which on GCP is the only way one
arises: the adapter wraps every other create failure in `ProviderError`.
The sweep then looked for a machine named `trainbox` "with no launch
row", found the ended first launch holding the id, and never saw the
machine. After the grace the new launch was closed with an audit row
saying no machine of that name was listed, while the same listing showed
it running. The machine was attributed to the old launch: adopted with
its connection mode, reaped on its idle timeout, and when it was
terminated the old row's `terminated_at` was rewritten, which turned a
settled one-hour cost into days. The mock GCP provider hands out random
ids, so no suite test could see any of it.

**What the rule does not cover, on purpose:**
- A machine listed as stopping under an ended launch's name is left with
  that launch. It may be that launch's own machine on its way out (a row
  is closed when its machine is seen stopping), and nothing in a listing
  tells the two apart. If it was the lost create's machine, deleted in
  the console before any sweep saw it run, the launch is closed as
  "nothing was started"; the audit row names the machine it saw.
- Lambda and Shadeform are unchanged. They issue the id and never issue
  it twice, so a row with the id is that machine's launch whatever state
  the row is in. Applying the rule there would bind a box whose listing
  has not caught up with its terminate to a later lost create of the
  same name, and Lambda deploy names repeat.

**Where the rule can be wrong:** a GCE instance that was stopped (not
deleted) outside Manifold, or stopped by GCE for host maintenance, has
its launch closed when the sweep no longer lists it, and can start again
under the same name. If a later launch of that name had its create cut
off by a restart (GCE refuses that create, since the name is taken) and
the old instance starts again inside the grace period, it is bound to
the later launch. It is then counted and idle-stopped under a launch
that did not make it. The same box today sits behind a terminated row,
counted by nothing. Telling the two apart needs the instance's creation
time, which the GCP adapter does not read (`created_at` is filled with
the time of the listing).

**Alternatives:**
- Refuse a launch on GCP whose name an older launch still holds as its
  instance id. No row would ever share an id, but every second deploy of
  one model (`serve-<model>`) and every reused name would be refused.
- Compare GCE's `creationTimestamp` with the time the create was sent.
  The exact test. It needs a real field mapped in the real adapter, which
  mocks cannot confirm, and a clock comparison across two machines.
- Make the mock GCP provider use names as ids. More faithful, and it
  changes what a large number of existing tests launch. The regression
  tests use a small provider with the real adapter's identity rule
  instead.

Tests:
`test_an_ended_launch_of_a_reused_gcp_name_does_not_hide_a_lost_creates_machine`,
`test_an_older_failed_gcp_launch_neither_hides_the_machine_nor_comes_back`,
`test_a_live_launch_of_the_same_gcp_name_still_holds_its_machine`,
`test_a_gcp_launch_that_ended_after_the_create_was_sent_keeps_its_machine`,
`test_a_stopping_machine_under_an_ended_gcp_launchs_name_stays_with_it`,
`test_where_the_cloud_issues_ids_an_ended_launch_keeps_its_machine`, and
`test_the_instance_id_is_the_name_and_the_adapter_says_so` (the flag is
set on the real adapter, where `_to_info` makes the id the name, and on
no cloud that issues its own ids).

### The "nothing was started" audit row says what the listing showed

**Decided:** `unconfirmed_create_resolved` has three wordings. Each
gives the time since the create was sent as it was, not the grace
constant.
- Nothing of that name is listed: as before, "no machine named X is
  listed on P, running or stopped, so Manifold concludes nothing was
  started".
- Machines of that name are listed and each carries another launch's
  instance id: the row lists them (instance id, running or stopped, the
  launch) and says none without a launch is listed.
- Nothing is listed now, but at an earlier sweep one was and the sweep
  would not choose an owner for it: the row says so, gives the reason,
  and says the launch is closed with no machine and no cost of its own.
  It does not say nothing was started.

**Why:** round three's text said "no machine named X was listed, running
or stopped, within 300s" in all three cases. In the second, one was in
that very listing (Lambda deploy names repeat, so an older `serve-<model>`
box is the usual case). In the third, one of the two creates did start
the machine, and both rows said nothing was started. The decisions are
unchanged; the audit log is what the owner reviews, and it stated things
that were not so.

The earlier-sweep note is kept in memory (`_ambiguous_creates`, now a
dict of launch id to reason). After a restart the row closes with the
first wording, which is true of what that process saw.

Tests: `test_the_resolved_audit_names_a_listed_machine_another_launch_holds`,
`test_the_resolved_audit_after_an_unchosen_machine_has_gone`, and the
audit assertions in the two GCP tests above.

### A lost create's machine is not cost-capped at a boot window nobody waited through

**Decided:** in `spend.launch_cost`, the `boot_timeout` ceiling of an
`unresolved` range applies only to a launch whose boot Manifold waited
on. A row that still carries `create_unconfirmed_at` and has a machine
was bound after the fact by the sweep; no boot wait ran. Its ceiling is
`resolved_at - launched_at` (or the last sighting plus the unwatched
hour, when there is one).

**Why:** the boot-window ceiling rests on "it was watched for that long
and did not come up". The case round three added binding for is the
opposite: the app was quit mid-create, the box ran five hours, and it was
terminated in the console just before the app came back. Found already
stopped, it reported a ceiling of one 40-minute boot window, flagged
`capped` with basis `boot_timeout`, below what it had billed. The floor
is still zero: nobody saw it run.

**How the rows are told apart:** the orchestrator clears
`create_unconfirmed_at` from every launch whose create answered, and
keeps it on a launch settled by the sweep, as the record. spend.py reads
that one column and nothing else about the orchestrator.

Test: `test_a_lost_create_found_already_stopped_is_not_capped_at_a_boot_window`.

### Smaller fixes from the same review

- **The boot timeout is time on the clock.** `_wait_until_active` added
  up its pauses and, since round three, the reads that got no answer. A
  read that did answer was not counted, so a cloud that takes 20 seconds
  to say "still creating" against a 10 second poll held a launch in
  `booting`, and its concurrency slot, about three times
  `boot_timeout_seconds`; with `boot_poll_seconds: 0` the sum never grew
  and the wait never ended. The wait now compares the event loop's clock
  with the moment it began. With the default settings a launch times out
  a little sooner than before (the read times used to come on top of the
  2400 seconds). Test:
  `test_reads_that_answer_count_toward_the_boot_timeout`.
- **The secret env-file's removal is attempted however its delivery ends.**
  `_run_task` wrote the file before the `try/finally` that removes it,
  guarded by `except Exception`, which a cancel is not. A shutdown that
  landed during the write's last SFTP round trip left the 0600 file with
  the token on the box: no `rm` was sent, and the remote trap never ran
  because the job's command had not started. The delivery is now inside
  the same `try/finally` as the run. One order changed with it: a
  delivery that fails now marks the job failed and then removes the
  file, where it used to remove first. The removal is one `rm` over
  the same connection: if that connection is dead at that moment, the
  file stays (round five, below).
  Test: `test_a_shutdown_during_secret_delivery_removes_the_file`.
- **An issued Shadeform name is forgotten at the start of
  `launch_instance`.** `_name_to_send` ran after the catalog read, so a
  missing key, an unreadable catalog, a bad type name or a cancelled
  launch each left one name in `_issued_names` for the life of the
  process. It is now the first statement in both the real and the mock
  adapter. Test:
  `test_an_issued_name_is_forgotten_when_the_create_never_goes_out`.
- **The two refusals nobody tested.** Round three's entry says every
  known answer clears the create stamp and cites a test that only raises
  Lambda's own errors. Removing the clear from the
  `ProviderCapacityError` or the plain `ProviderError` branch passed the
  whole suite. `test_a_providers_own_refusal_clears_the_create_stamp`
  covers both, and checks the stamp is present while the call is in
  flight.

### Found and not fixed in round four

- Outside the unconfirmed-create lookup, an ended launch row on GCP is
  still read as the launch of whatever machine carries its name now:
  the instances view attributes the machine to it, startup adoption
  dials with its connection mode, the idle reaper uses its timeout, and
  `terminate` stamps its `terminated_at` again, which rewrites a settled
  cost. This is reachable when the machine has no newer row of its own:
  an instance stopped outside Manifold (or by GCE for host maintenance)
  and started again after its row was closed, an instance made outside
  Manifold with the `manifold` label under an old launch's name, and the
  seconds between a restart and the first sweep in the case fixed above
  (adoption runs first, so the connection opened then keeps the old
  launch's connection mode until it drops). Predates Phase 117.
- The same reuse means everything keyed on the instance id alone
  matches every row that has it on GCP. `mark_launches_seen` stamps
  `last_seen_at` on the older rows too, and `spend.launch_cost` reads an
  older FAILED row (no `terminated_at`) as `orphaned` for as long as a
  newer machine of its name is listed, then as an `unresolved` range
  whose floor runs to that newer machine's last sighting. An older row
  with `terminated_at` (the case fixed above) is unaffected: a seen stop
  outranks everything in spend.py. The task-duration join counts a task
  once per row. All of this happens on any reuse of a failed GCP
  launch's name, with or without a lost create. Predates Phase 117.
- The GCP adapter fills `created_at` with the time of the listing (so
  does Lambda's, whose API reports none). GCE does report a creation
  time; reading it would let the lookup above prove which machine is
  new instead of inferring it from the old row. To confirm at the first
  live GCP launch, together with the rule itself: restart the backend
  during an insert under a name used before.
- `boot_poll_seconds: 0` is still accepted by config.py. The boot wait
  now ends at its timeout, but until then it reads the provider with no
  pause.
- A Shadeform name handed out by `create_name` stays in memory if the
  launch pipeline fails between that call and `launch_instance` (building
  the boot script, or the row update). Nothing known does.
- The earlier-sweep note in the audit row does not survive a restart
  (above).

## 2026-12-11 - Phase 117: review round five (report only, nothing changed in code)

**What.** Two reviewers read the exact diff of the round-four repair
(reconcile and spend; the dispatcher's secret file, the boot wait and
Shadeform names). Neither found a defect that had to be fixed before the
phase gate. Three small ones are recorded here instead of fixed, and two
sentences in the round-four entry that claimed too much were corrected
above. The review loop stops here: five rounds found 4, 10, 4, 1 and 0
confirmed defects.

**Why stop instead of a sixth repair.** Every item below is a narrow GCP
race around a reused instance name plus a backend restart in the middle
of a create, or predates this phase. Each repair so far has itself
needed review, and the remaining cases are better settled with one live
GCP launch (read GCE's own creation time, see round four's list) than
with a fourth inference rule.

### Found and not fixed in round five

- **GCP: an old launch stamped as ended AFTER the new create was sent
  still hides the new machine.** `terminated_at` records when Manifold
  learned of the end, and the GCP adapter learns it up to about 20
  seconds after GCE has freed the name (it polls the delete operation).
  A same-name create sent in that gap, followed by a backend restart
  during its insert, is settled as "nothing was started" while its
  machine runs, and the machine is shown under the old launch. Needs a
  same-name create racing a terminate and a restart mid-insert.
- **GCP: a bound launch that is older than the ended one is not "the
  newest".** A launch that sat in `retrying` while a later launch of the
  same name ran and ended, and whose own create was then lost, is bound
  correctly, but `find_launch_by_instance` still returns the later,
  ended row. The bound launch stays `failed` over a running machine
  (the orphan rule skips it) and `terminate` stamps the wrong row. The
  later launch's whole life has to fit inside the first one's retry
  window.
- **The secret env-file stays on the box when the SSH connection is dead
  at removal time.** A delivery that fails because the link dropped
  after the file was created is followed by one `rm` over the same dead
  link; that fails, and nothing sends it again after the reconnect. The
  job's own remote trap cannot help because the job never started. The
  file is 0600 from creation and lives until the instance is
  terminated. Predates Phase 117 (the old code made the same single
  attempt); a fix is a cleanup of `/tmp/manifold-secret-*.env` on
  reconnect.
- **A listing read before a create answered can fail a fresh launch.**
  `instances_with_state` lists Lambda first and then waits for the other
  clouds. A Lambda create that answers in that gap is judged against the
  older Lambda listing: the row was marked failed ("disappeared from the
  provider") with `terminated_at`, then repaired to active with the stamp
  still set, so spend showed a running machine as billed at $0.00.
  Present before this phase; a third cloud to wait for makes the gap
  longer.
- `ssh.command_timeout_seconds: 0` is accepted by config.py and means no
  timeout, which would let a shutdown wait without limit on the secret
  file's removal.
- Not checked against a cloud: GCE instance names are unique per zone,
  so two same-named machines in different zones would share one id in
  Manifold.

## 2026-12-11 - Phase 118: cluster foundations (one admission, node status, teardown, one idle unit)

The orchestrator, database and dispatcher groundwork for clusters of N
machines. What this entry covers is built so it holds whatever the owner
answers to the three open questions (how the network between the nodes
is confined, whether WireGuard may edit cloud firewalls, and whether
multi-node is on by default). Nothing here builds or depends on the
mesh: no template, cloud-init, firewall, mesh bring-up or dispatcher
network change. A cluster of more than one node is admitted, created
and tracked, and waits in `mesh_state: pending` until the mesh stage
exists. Until then its nodes are separate machines that cannot reach
each other privately, and nothing says otherwise: the cluster stays
`provisioning` with a `status_detail` that says it is waiting for the
mesh, and the MCP tool's description says not to start distributed
work across it.

### One admission for the whole cluster, written in one transaction

**Decided:** `request_launch` is now two steps with no await between
them: `_admit_launch` (every validation, `policy.yaml`, `_guard_capacity`
and the fallback types; it returns a `LaunchAdmission` and writes nothing
but audit rows) and the synchronous `_commit_launch` (the row, the plan,
the task). `request_launch` is `admit(added_count=1)` then commit, so its
behaviour, its refusals and their order are unchanged:
`validate_max_active` still runs after the guard, where it always ran,
and the policy refusal still reads "Launch denied by policy".

`launch_cluster` runs ONE admission with `added_count=node_count` and
`allow_fallback_types=False`, then `_commit_cluster` writes the cluster
row, N launch rows and N `cluster_nodes` rows in one transaction
(`db.create_cluster_with_nodes`, which writes each launch row with the
same INSERT as `create_launch`, `Database._launch_insert`), and only
then starts the N launch tasks. The plans are built before the
transaction, so the only step after the rows exist is `create_task`.

**Why:** the guard counts pending launch rows. Its last await comes
before that count, so a guard followed by synchronous writes cannot be
interleaved with another admission. The Phase 74 shape (one guard, then
one `request_launch` per node) awaited provider calls between nodes, and
each node re-ran the guard with `added_count=1`: a launch running at the
same time could be admitted between node 0 and node 1, failing node 1
after node 0 was in and billing. A failure inside the transaction rolls
back every row, so no admitted-but-unusable node holds a guard slot.

**Alternatives:**
- An `asyncio.Lock` around every admission. Serializes all launches
  behind provider round trips, and does nothing for a failure half way.
- Admitting per node and rolling back on a refusal (Phase 74). The
  rollback itself awaits, and a node already being created cannot be
  rolled back without the in-flight-create problem below.

### Every node is the same machine: no fallback types

**Decided:** cluster nodes never use `launch.fallback_instance_types`.
Every node is the requested type, on the same provider, in the same
region.

**Why:** the guard approved `node_count x price` of that type, and
anything distributed on the cluster will be planned around its GPU
count. A node that came up as a different type would break both.

### Shape checks before any I/O; `clusters.max_nodes` is the one switch

**Decided:** `_cluster_mesh_mode` checks, before any provider call or
row: `1 <= node_count <= clusters.max_nodes` (config.yaml, default 8,
one value in `config.DEFAULT_CLUSTER_MAX_NODES`); a mesh mode from the
request or `clusters.mesh_mode`. A GCP data volume is refused for more
than one node right after the provider is resolved, still before any
call. Multi-node refusals keep the reason code `multi_node_unsupported`.
`node_count` below 1 is a plain validation refusal (it is not a
multi-node question). `max_nodes: 1` turns multi-node off, with its own
wording ("switched off"), and the loader reads anything below 1 as 1.

**Why:** whether multi-node is on by default is the owner's call, still
open. Making it one value means that answer is a one-line change. Note
that the shipped guardrails (`max_concurrent_instances: 1`) refuse every
cluster of more than one node on concurrency until the limit is raised,
so multi-node is in practice off on a fresh install either way.

A Persistent Disk attaches read-write to one instance at a time. Each
node's `_admit_gcp_volume` would see the disk free before the others
exist, and the second create would fail on GCE with the disk in use.

### The mesh mode is recorded, not built

**Decided:** a cluster of more than one node records `mesh_mode`
(`tailscale` or `wireguard`, `config.CLUSTER_MESH_MODES`) and
`mesh_state: pending`, on the cluster and on each node. The automatic
default is `tailscale` only when `TAILSCALE_AUTHKEY` is set, otherwise
`wireguard`. A request naming `tailscale` without the key is refused. An
unknown `clusters.mesh_mode` in config.yaml is refused at launch, naming
the key, rather than read as automatic. A one-node cluster records no
mesh (`mesh_mode` and `mesh_state` null): it has none. `mesh_cidr` stays
null; the mesh stage allocates ranges.

**Why:** the stored value is all this stage needs, and refusing a
tailscale mesh without a key now is free. A typo in a setting that
decides how machines are networked must not silently become the other
mode.

### Node names: manifold-c-<cluster id>-n<rank>

**Decided:** each node's machine is created under
`cluster_hostname(cluster_id, rank)`, stored in `cluster_nodes.hostname`:
lower-case letters, digits and hyphens, at most 63 characters. The
cluster's whole 12-character id is used, not a shorter prefix. The rank
is the existing `node_index` (0 is the head), exposed in the API as
`node_rank` too: one stored value under two keys, never two numbers.

**Why:** the name has three jobs: a valid GCE instance name, a valid
tailnet/MagicDNS host name, and the name the reconcile sweep binds a
create with a lost answer by. Unique per node and per cluster makes the
third unambiguous (two creates of one name are exactly the case Phase
117 round three refuses to guess about). The old head name
(`<workspace name>-head`) is gone for new clusters. On Shadeform,
`create_name` still changes the name the machine actually gets; the
column records the name Manifold asked for.

### A node's status is its own; the launch's status is returned beside it

**Decided:** `get_cluster_nodes` no longer overwrites
`cluster_nodes.status` with the launch row's status. It returns `status`
(the node's: booting | provisioning | active | failed | terminated,
`db.node_status_from_launch`) and `launch_status`, plus
`lambda_instance_id` and `node_rank`. The migration that adds the Phase
118 columns (clusters: provider, created_by, connection_mode, mesh_mode,
mesh_cidr, mesh_state, mesh_error, status_detail, teardown_requested_at,
teardown_requested_by; cluster_nodes: hostname, mesh_ip, mesh_state,
mesh_error, nccl_interface, status_detail) runs one data step, only on
the open that adds `cluster_nodes.hostname`: every node status is
rewritten from its launch row.

**Why:** the column used to be written once at insert and then hidden
on every read, so its stored values are stale ('launching' on a
workspace terminated months ago). Shown as the node's own status without
the backfill, they would be false.

### The cluster's status is derived by a sweep that never destroys

**Decided:** `Dispatcher._sweep_clusters` runs on the telemetry tick,
after every box's provisioning gate, and calls
`Orchestrator.sweep_cluster` for every cluster that is not terminated or
failed (skip-not-queue per cluster id, like the provisioning sweep). The
derivation is pure (`derive_cluster_state`) and reads only launch rows:

- teardown requested and every node gone: `terminated`;
- every node gone with no teardown asked for: `terminated` when every
  node was terminated (one at a time, outside a cluster teardown, which
  `status_detail` says), `failed` otherwise;
- any node failed (a boot timeout, a provisioning timeout, no capacity,
  an unconfirmed create), or terminated outside a teardown: `degraded`,
  with one reason per node in `status_detail` and the node's own in
  `cluster_nodes.status_detail`;
- any node still booting or provisioning: `provisioning`;
- every node active: `active` for one node; for more, `active` only when
  the mesh stage says `mesh_state: ready`, `degraded` when it says
  degraded, otherwise `provisioning` (waiting for the mesh).

"Gone" is `launch_gone`: terminated, or failed with the machine seen to
stop or concluded gone, or failed with no machine and no unsettled
unconfirmed create. No launch row is "cannot tell", never gone.
`head_ip` is node 0's address, which `_open_connection` records on the
node row for every path that connects (launch, resume, adoption): the
launch row does not keep it.

**Why:** the existing timeouts already fail the launch rows, so the
cluster's status is a reading of them. Nothing in the sweep can
terminate: a node that failed to boot may hold the only copy of
something, and teardown stays with a person or the idle sweep's guarded
path. Nothing ever wrote `active` before this, so the dashboard's SSH
button (which needs it) never appeared.

### Teardown: all nodes at once, rescue first, idempotent, nothing lost track of

**Decided:** `terminate_cluster(cluster_id, force=False, caller=None,
confirm_owner="", reason="")`:

- checks the cluster's owner once, before any node is touched, when a
  caller is given (the route now passes `current_principal()` and
  `confirm_owner`, as `DELETE /instances/{id}` does). A refusal is
  `TerminationRefused`, which now names a "Cluster" when it is one;
- stamps `teardown_requested_at`/`_by` (the first request only);
- takes every node down concurrently (`asyncio.gather`), each through
  `terminate(force=force, caller=...)`, and reports per node: rank,
  launch id, instance id, hostname and an outcome: `terminated`,
  `already_terminated` (not touched again), `not_running` (failed and
  known gone), `blocked` (with `unpersisted_files` and the `rescue`
  report from `TerminationBlocked`), `refused`, `create_unconfirmed` or
  `error`. `terminated` and `error` keep the keys the dashboard reads;
- stops a node's launch task before anything else. If the task was
  inside its create call (the stamp is set), the node is recorded as an
  unconfirmed create with `_record_unconfirmed_create`, not closed as
  terminated: the reconcile sweep then binds a machine of that name to
  it, or concludes after the grace that none was started. This fixes the
  round-three finding that a cluster teardown during a create left a
  possible machine no sweep would ever match. Cancelled between attempts
  (no stamp), it is closed as terminated: no create was in flight. After
  the create answered, the task is only waiting for boot or
  provisioning, and is stopped so it cannot write `failed` over the
  `terminated` this teardown records;
- sets the cluster `terminated` only when every node is gone, through
  the same derivation the sweep uses, and audits as the caller
  (`terminate_cluster`, or `terminate_cluster_incomplete` naming the
  nodes left).

**Why:** the old loop was sequential (N rescues of up to 600 seconds
each), skipped the ownership guard, folded a block's files into a
string, terminated already-terminated nodes again (the real Lambda
client raises on a missing id, so a retry after a block could never
finish) and marked the cluster terminated as soon as no report had an
error.

### Each cluster node rescues into its own folder

**Decided:** `data_safety.backup_destination`. A single instance's
rescue still goes to `/lambda/nfs/<fs>/ephemeral-backup/`, byte for
byte. A cluster node's goes to
`/lambda/nfs/<fs>/ephemeral-backup/<cluster id>/n<rank>/`. A cluster id
or rank that is not plain is refused (the path is in a shell command),
which the rescue reports as a failed sync, so the files stay counted as
unsaved.

**Why:** the nodes share the filesystem and the rescue copies each
node's whole scratch dir. Into one folder, the same path on two nodes
was overwritten while both rescues reported success, and the terminate
that followed destroyed the copy that lost.

### Idle and the ceilings judge a cluster as one unit

**Decided:** in `_check_idle`, every node goes through the same checks
as any instance, but a destroy verdict for a node of a live cluster is
recorded, not acted on (`_reap`), and `_judge_clusters` decides after
the loop:

- a node's idle clock is the most recent activity of any node of its
  cluster, so traffic to the head (the gateway, a terminal, a job)
  keeps the workers' countdowns where the head's is;
- the cluster goes down for idleness only when every node that may
  still have a machine reached the idle verdict in the same pass. Any
  node serving, loading, busy, booting, pinned by a batch job, kept
  alive, unreachable or without a connection holds all of them, and the
  others say so (`cluster_active`, naming the node and its state);
- one node past `max_lifetime` or `max_active` takes the whole cluster
  down, unless a node that was ever reachable is unreachable now (its
  files cannot be saved), runs a batch job, or belongs to an
  auto-managed job. Then nothing goes down and the deferral is noted
  once on the node that hit the ceiling;
- either way the call is `terminate_cluster(force=False)`, with the
  same blocked-retry backoff as `_terminate_for`, keyed by the cluster.
  Never force, never one node.

Instances that belong to no cluster take exactly the old path; the
golden idle matrix is unchanged and green.

**Why:** the gateway only touches the head, so per-node judging reaped
workers in the middle of inference; and one node reaped alone (by idle
or by its ceiling) leaves the rest billing for a cluster that no longer
works.

**Alternatives:** making `touch_activity` copy every touch to the
siblings. It covers traffic but not the protections that touch nothing
(a batch job, keep-alive, booting), and it puts a database read on the
gateway's per-request path.

### Found and not fixed (outside this stage)

- Untargeted manual jobs can still be dispatched onto a cluster node
  (`_pick_dispatchable` only excludes auto-managed boxes).
- The instances payload does not say which cluster a box belongs to.
- The dashboard styles only `active` and `provisioning`, types
  `node_count` as the literal 1, and its launch form still says separate
  machines are not connected (true until the mesh stage).
- The policy's hourly rate cap is per instance, not the cluster's total,
  and `require_max_lifetime` still denies every cluster: the cluster
  launch takes no `max_lifetime_seconds`.
- A machine that the reconcile sweep binds to an unconfirmed create of
  a cluster that is being torn down is not terminated by any sweep. The
  cluster stays open and says why; running the teardown again removes
  it. The idle sweep will judge it as part of the cluster once it is
  connected.
- A teardown can still take longer than an MCP client's 60 seconds when
  a node's rsync is long; the nodes now run at once, so it is the
  longest node, not the sum.
- Not tested against a real cloud: everything here is mocks only.

## 2026-12-11 - Phase 118: the pure mesh module (keys, addresses, configs, probes, verdict)

**What.** `backend/app/cluster_mesh.py` holds every decision about the
private network between the nodes of a multi-node cluster and none of the
doing: no SSH, no subprocess, no socket, no file, no logging (a test
checks the imports and calls). It makes WireGuard keys, hands out mesh
address blocks, checks a node's routes for overlap, validates mesh IPs,
renders wg-quick configs, names nodes, parses what the nodes report, and
decides whether a mesh is proven. `tests/test_cluster_mesh.py` covers it
with mocks only (251 tests).

**What it deliberately does not decide.** How the network is confined
(host firewall or container namespaces), whether WireGuard may edit cloud
firewalls, whether multi-node is on by default, whether `NCCL_IB_DISABLE=1`
is forced, which underlay address a peer dials (public or provider
private), and whether a cloud with closed inbound UDP gets a hub-and-spoke
layout. Those wait for the owner. The module is written so that every
answer can use it unchanged: probes are parsed wherever they were taken,
and the renderer takes whatever endpoint it is given.

### Addressing

- **Default supernet 10.77.0.0/16, one /24 per cluster, node address =
  block + rank + 1.** The brief's 10.200.<n>.0/24 collides with Google
  Cloud: an auto-mode VPC (the default network, where Manifold's GCP
  nodes land) gives each region a /20 inside 10.128.0.0/9, and
  europe-west9 is 10.200.0.0/20. 10.77/16 is outside that, outside
  Kubernetes' default service range 10.96.0.0/12, away from the low
  10.0.x blocks clouds and VPNs use first (Lambda's API example private
  IP is 10.0.2.100), and outside every Docker default pool.
- **Hard refusals.** A supernet or block must be RFC 1918 and must not
  overlap 10.128.0.0/9 (GCP auto mode), 100.64.0.0/10 (Tailscale and
  CGNAT), 172.17.0.0/16 (Docker's bridge) or 169.254.0.0/16 (link-local
  and cloud metadata). So 10.0.0.0/8 and 172.16.0.0/12 are refused as
  supernets.
- **No default is safe everywhere, so the per-node check is the real
  guard.** `check_mesh_overlap` reads a node's own `ip -j route` and
  `ip -j addr`. The default route is not an overlap (the mesh's more
  specific route wins and takes nothing the default route promised).
  Every other route or address that meets the block is reported, both
  inside it and around it (a 10.0.0.0/8 route would lose part of its
  range to the mesh). The mesh's own route and address on the mesh
  interface are ignored, so the check can be repeated after bring-up.
  Unreadable input is "unknown", never "clear". The overlaps feed
  straight into `allocate_mesh_cidr(avoid=...)`.

### Mesh IPs

- wireguard: inside this cluster's block, not its network or broadcast
  address, and (when a rank is given) exactly that rank's address.
- tailscale: inside 100.64.0.0/10 AND equal to the IP the node itself
  printed for `tailscale ip -4`. The brief's "10.200.* or 100.*" prefix
  test is wrong: 100.0.0.0-100.63.255.255 and 100.128.0.0 upward are
  public internet space.
- Both modes: IPv4 only; loopback, unspecified, link-local, multicast,
  reserved and every global address are refused. `require_mesh_ip`
  returns the normalised address, and callers must use that value.

### Keys

- **Made on the backend, as the brief says, with `cryptography`'s X25519,
  clamped explicitly** the way `wg genkey` does. The library already
  clamps, but that is its backend's behaviour, not a promise. Preshared
  keys are 32 random bytes, one per pair of ranks, so recorded traffic
  stays sealed even if Curve25519 falls later. Checked against the RFC
  7748 test vector.
- **Secrets live in types that cannot leak by accident.** repr, str and
  format show "redacted"; pickle, copy and deepcopy raise; attributes are
  read-only. The value comes out only through `reveal()`, which the
  renderer calls. A rendered config is the same kind of holder, with a
  secret-free `summary` for audit rows.
- **Errors never quote a key, not even a "public" one.** The value in a
  public-key slot may be a private key put in the wrong place. The
  renderer also refuses when any member's public key equals one of the
  secrets it holds, because that mistake would copy a secret into every
  other node's file. Tests check repr, str, format, logging (caplog),
  pickle errors and full formatted tracebacks for any 16-character piece
  of any secret.
- **`wg show <iface> dump` prints the private key and every preshared
  key.** The parser reads past both and keeps only whether a preshared
  key is set. The raw output must never be logged or stored by the
  caller.
- **Alternative not taken:** each node runs `wg genkey` itself and the
  backend only ever learns public keys. That is stronger (no private key
  ever crosses SSH) but the brief asks for backend generation; switching
  later needs a renderer variant that leaves PrivateKey to the node.
- Keys are not persisted by this module. If a later stage keeps none, a
  restart in the middle of configuring means new keys and every config
  rewritten, which is idempotent at the cluster level.

### The wg-quick config

- One `[Peer]` per other member, in rank order, from the member list and
  nowhere else, each with `AllowedIPs` = that member's /32, its
  PresharedKey, `Endpoint host:port` and `PersistentKeepalive = 25` (the
  interval WireGuard's docs suggest for NAT and firewalls). A preshared
  key for anyone outside the list is refused. Same input, same text.
- **`Address` carries the block's /24, not a /32.** The research
  suggested a /32 with per-peer routes. With the /24 the kernel routes the
  whole block into the tunnel, where WireGuard drops anything addressed
  to a non-member; with a /32, a packet for an unused mesh address would
  follow the default route out of the public interface in clear text
  (and on GCP could reach another VM). Fail closed wins.
- **Table left at wg-quick's default (auto), MTU left out unless given**,
  so wg-quick sets it from the underlay (route MTU to the peers minus
  80). The kernel's fixed 1420 is wrong whenever the path MTU is under
  1500.
- Endpoints must be an IP literal or a DNS name. Whitespace, newlines (an
  injected `[Peer]`), loopback, link-local, multicast and addresses
  inside the mesh block are refused.

### Hostnames

`manifold-c-<cluster_short>-n<rank>`, where `cluster_short` is the
12-character cluster id. The name must pass both Lambda's rule
(`^[a-z0-9][0-9a-z-]{0,62}$`) and Tailscale's label rule (no trailing
hyphen); the check uses the intersection. Peers are still found by IP,
because Tailscale renames a duplicate to "<name>-1" for good.

### Parsers: unreadable is "unknown", never a default

- **ping** is "reached" only with the PING header naming the target, a
  statistics line with a reply counted, and every reply line from the
  target. `MockSSHConnection` answers `mock output of: ping -c 1 -W 2
  10.77.3.2` with exit status 0: the address is in the text and the exit
  status says success. A parser that trusted either would mark a mock
  cluster ready, so a test feeds exactly that answer.
- **wg dump** handshake ages use the node's own clock, read in the same
  command (`date +%s; wg show wg-manifold dump`). Under 180 s
  (WireGuard's Reject-After-Time) is "recent". No clock or a handshake
  time in the future is "unknown"; 0 is "never". One malformed line
  makes the whole dump "unknown".
- **tailscale ping**: the last pong's path counts (paths start on DERP and
  upgrade). No pong is "unknown", not "not reached": the failure wording
  is not a documented format.
- **Fabric**: the input is `grep -H .` over
  `/sys/class/infiniband/*/ports/*/{state,link_layer}`. "" means no RDMA
  device; None means the probe did not run. A port counts when ACTIVE
  with link layer InfiniBand or Ethernet (RoCE), as NCCL itself judges.
  rxe and siw (software) devices are not a fabric, but NCCL may still use
  them, so they count toward "NCCL would use RDMA unless
  NCCL_IB_DISABLE=1". A detected fabric is reported, never assumed.
  `NCCL_SOCKET_IFNAME` uses the exact-match form `=wg-manifold` (a plain
  prefix would also match longer names), `GLOO_SOCKET_IFNAME` the bare
  name, and `NCCL_SOCKET_FAMILY=AF_INET` because tailscale0 also carries
  an IPv6 address. All three are absent unless the mesh interface is up.
- **Listener audit** (`ss -Hltnup` / `ss -Hlunp`): each socket is
  loopback, mesh, wildcard or public. "public" means any other specific
  address, which includes a provider-private underlay IP: reachable off
  the box either way. A wildcard bound to the mesh device (`%wg-manifold`)
  is mesh. ss prints its Netid column only for more than one protocol,
  so single-protocol output needs `protocol=`. One unreadable line makes
  the audit "unknown". Which listeners are acceptable is not decided
  here; that depends on the confinement answer.

### verify_mesh_connectivity

- Ready only when every node is sound and every required direction is
  proven "reachable". States: reachable, relayed, unreachable,
  misconfigured, unknown. A missing probe, a mock answer or garbage is
  "unknown", and unknown is never ready.
- **Every ordered pair is required by default, not only head <-> worker.**
  NCCL rings and pipeline stages connect workers directly, and in a full
  WireGuard mesh each pair is its own tunnel that can fail on its own (a
  firewall that blocks worker-to-worker UDP passes every head check).
  `require_all_pairs=False` gives the brief's head <-> worker set.
- **wireguard proof** = the ping reached the target, and the source's
  interface runs the planned key, has the target's planned key as a peer
  allowed exactly its /32 with a preshared key, and holds a handshake
  inside Reject-After-Time. The handshake is what shows the reply came
  through the tunnel from the right member. A reply without one is
  "unknown". A node with any peer the plan does not name is not sound.
- **tailscale proof** = the target reported this address itself, the ping
  reached it, and `tailscale ping` shows a direct path. A DERP or
  peer-relay path is "relayed", not ready, unless
  `require_direct_path=False`: the research says not to call a
  DERP-only path ready for NCCL.
- A node also needs its mesh interface up (so NCCL and Gloo have a name
  to pin) and its RDMA state known. A detected fabric does not block;
  it is listed in `notes` with the NCCL_IB_DISABLE fact.

### For later stages

- `cryptography` is imported directly here but is only a transitive
  dependency (asyncssh requires it; 49.0.0 is locked). It should be named
  in `pyproject.toml`; this stage does not own that file.
- Run each probe where the workload's network lives (host or container
  namespace), and pass the node's `date +%s` with every wg dump.
- Not verified on real machines: everything here. NCCL over `wg-manifold`
  or `tailscale0`, iputils output on the providers' images, and the
  `ip -j` JSON of their iproute2 versions are all taken from the research
  and from the tools' documented formats.

## 2026-12-11 - Phase 118: the mesh comes up behind a host firewall (stage 2a)

Stage 2a brings the private mesh between a multi-node cluster's nodes up,
proves it, and confines it behind a host firewall on every node, as the
owner decided. New: `cluster_firewall.py` (pure: the nftables table, its
systemd unit, the member set, the boot block, the read-back check),
`mesh_stage.py` (I/O only: the commands, run over each node's managed SSH
connection), the mesh driver in `Orchestrator.sweep_cluster`,
`GET /clusters/{cluster_id}/mesh` (viewer) and the MCP tool
`get_cluster_mesh_status`. Tests: `tests/test_mesh_stage.py`, against a
scriptable fake node. Nothing here has run on a real cloud.

### The hard rule, amended (owner-approved)

**Decided.** The CLAUDE.md rule "Nothing on a GPU instance listens on a
non-loopback interface except sshd" is amended, and its text points here.
The exact boundary:

- **Public network, cluster nodes.** A node of a cluster with more than
  one node admits from the public network only sshd (TCP 22) and the
  mesh's UDP port (the WireGuard ListenPort, 51820 by default, or
  tailscaled's 41641), plus replies to its own connections and the ICMP,
  ICMPv6 and DHCP traffic listed below. This is enforced by a host
  firewall installed at boot, before anything that listens, and it is
  read back and verified before the cluster can be ready.
- **Behind the firewall.** Distributed-compute processes on a cluster
  node (Ray, NCCL, Gloo, the torch rendezvous store, vLLM's and SGLang's
  message queues) may listen on all interfaces. Only this cluster's own
  members reach them, and only over the mesh interface.
- **Model HTTP APIs** still bind 127.0.0.1 on the head and are reached only
  through Manifold's SSH forward, cluster or not.
- **Single instances and one-node clusters** are unchanged: no firewall
  block, and their boot script is byte for byte what it was (direct-ssh);
  see below for the Tailscale-mode change.
- **Tailscale mode already broke the letter of the rule before this
  phase**, for single instances too: tailscaled binds UDP 41641 on every
  interface (IPv4 and IPv6), `tailscale up --ssh` claims TCP 22 on the
  tailnet address (Tailscale SSH, served from tailscaled's own network
  stack), and tailscaled serves a peer API on the tailnet address (bound
  to tailscale0). None of those is new here; they are named now. The
  cloud_init.py comment that said "Adds no public listener; tailscaled
  talks outbound only" was false and is corrected.

**Why a firewall and not flags.** The research, checked against the
runtimes' own source, found that no flag confines these processes:

- Ray's GCS, raylet, object manager, core-worker range and agent gRPC bind
  every interface whenever the node address is not loopback; there is no
  bind-address setting. Every torch TCPStore (vLLM's, SGLang's
  `--dist-init-addr`, torchrun's, DeepSpeed's) binds `::` or `0.0.0.0`
  whatever host it is given.
- Binding a socket to a mesh address does not confine it to the mesh
  interface: Linux accepts a packet for any of its own addresses on any
  interface (the weak host model; Tailscale's own source says so and binds
  its peer API to the device for that reason).

So the rule keyed on the INPUT INTERFACE (`iifname <mesh> ip saddr
@mesh_members accept`, everything else dropped) is load-bearing, not
defense in depth. The alternative, a container network namespace whose
only interface is the mesh, breaks the containers' internet egress (model
downloads) and the dispatcher's `-p 127.0.0.1` path to the head's API.

### Where the research overrides the brief

- Tailscale mode is not "zero new public listeners" (above), and a mesh
  address check of "starts with 100." accepts public addresses: tailnet
  addresses are 100.64.0.0/10 only. The parser and the member set refuse
  anything else (100.200.1.1 and 8.8.8.8 are tested).
- WireGuard on Lambda needs the owner to open the UDP port: Lambda's
  firewall admits only TCP 22 and ICMP by default. GCP's default network
  drops inbound UDP from external addresses and admits internal traffic.
  Shadeform documents no networking between instances, so a WireGuard
  cluster there is refused at launch (shape check, before any I/O), with
  tailscale named as the way.
- Ubuntu's stock /etc/nftables.conf begins with `flush ruleset`, and
  nftables.service runs it on start and reload and flushes everything on
  stop and on a package-upgrade restart. An enabled nftables.service would
  wipe Docker's, Tailscale's and Manifold's rules. So: a dedicated table,
  never `flush ruleset`, never nftables.service (masked, below).
- vLLM needs `VLLM_HOST_IP=<mesh ip>` on every node, and its image no
  longer installs Ray (vLLM PR #36170). SGLang 1.0 needs
  `SGLANG_HOST_IP=<mesh ip>` on every node, rejects `--dp-size > 1` with
  `--nnodes > 1` (use `--attn-dp-size`), has no `--enable-ep-moe`
  (`--ep-size`), and its `--host` already defaults to 127.0.0.1. Ray 2.61
  turns token auth on by default, `ray start --head` aborts without a
  token, and the token must never be on a command line;
  `RAY_enable_metrics_collection=false` removes the metrics exporter.
  `NCCL_SOCKET_IFNAME` takes `=wg-manifold` for an exact match,
  `GLOO_SOCKET_IFNAME` the plain name, and NCCL uses an ACTIVE
  InfiniBand/RoCE device unless `NCCL_IB_DISABLE=1`, which would carry
  bulk data off the encrypted mesh. None of this is in a template yet
  (the serving stage); the mesh check records what each node needs.

### The host firewall

**Decided.** `table inet manifold_cluster`, one input base chain, policy
drop, IPv4 and IPv6 in one table. In order:

- `iif "lo" accept`: the node talking to itself.
- `ct state established,related accept`, then `ct state invalid drop`:
  replies to connections the node made (package installs, image pulls,
  DNS, the SSH forward's return path from a container).
- ICMP `destination-unreachable`, `time-exceeded`, `parameter-problem`:
  path MTU discovery ("fragmentation needed" is a destination-unreachable
  code) and the error replies TCP depends on. Errors for the node's own
  flows are also `related`; these cover the rest, because a host-wide PMTU
  black hole stalls TCP in ways nothing reports.
- ICMPv6: the same errors plus `packet-too-big` (IPv6 PMTU), neighbour
  discovery (`nd-router-advert`, `nd-neighbor-solicit`,
  `nd-neighbor-advert`) and `mld-listener-query`: without ND an IPv6 host
  loses its neighbours and default route. RFC 4890's host list.
- No echo request from the public network: nothing needs it to stay up,
  and the mesh check pings over the mesh interface, which the member rule
  covers.
- `udp sport 67 udp dport 68` and `udp sport 547 udp dport 546`: DHCP and
  DHCPv6 replies to the node's client. Most clients read through packet
  sockets that bypass netfilter anyway, but a renewal over a UDP socket is
  answered by unicast. ufw's stock rules admit the IPv4 pair for the same
  reason. A spoofed reply still has to match the client's transaction.
- `tcp dport 22 accept`, on any interface (the backend's own SSH, over
  the public address or a tailnet address).
- `udp dport <mesh port> accept` from anywhere: WireGuard answers nothing
  that is not authenticated, and tailscaled needs it for direct paths.
- `iifname "<wg-manifold|tailscale0>" ip saddr @mesh_members accept`: on
  the mesh interface, this cluster's own members only. The set
  (`type ipv4_addr`) is empty at boot and filled by the mesh stage over
  SSH. With Tailscale this also shuts the rest of the user's tailnet out of
  everything listening on a node (the default tailnet policy is
  allow-all), except Tailscale SSH, which tailscaled serves from its own
  network stack: that stays governed by the tailnet's ACLs.

**Loading it.** Written by the boot script to
`/etc/manifold/cluster-firewall.nft` and loaded by
`manifold-cluster-firewall.service` (oneshot, `DefaultDependencies=no`,
`Before=network-pre.target`, `After=nftables.service`, `WantedBy=
sysinit.target`, the same early slot the stock unit uses). The file
replaces only its own table with the add-then-delete idiom (`table`,
`delete table`, then the definition), which works on jammy's nft 1.0.2
(`destroy table` does not exist there); `nft -f` applies it atomically.
No `ExecStop`: stopping the unit leaves the table in place. `ExecStartPost`
re-applies `/etc/manifold/cluster-members.nft` when the mesh stage has
written it, so the member set survives a reboot too.

**nftables.service is masked, never stopped.** Masking keeps anything from
starting it (and so from flushing every table); stopping it would run its
flush right then. A package upgrade's restart of a masked unit fails, and
debhelper's scripts ignore that failure.

**First in the boot script.** The block runs right after `export
DEBIAN_FRONTEND`, before the driver, Docker, the sidecar and Tailscale, so
nothing that listens is ever up without the table. Under the script's
`set -e` a table that cannot be loaded stops the script there; nothing
else is installed on a host with no firewall, and the mesh check reports
the table missing (fail closed). WireGuard nodes also get
`wireguard-tools` there (no key: keys never go into user data, which the
provider stores).

**Docker.** Host-networked containers live in the host's network
namespace, so the input hook sees their listeners exactly as it sees the
host's: the table confines them. Bridged containers are unaffected: their
traffic to and from the internet crosses the forward hook, which this
table does not touch, and Docker's own rules stay as they are. Two
consequences: a bridged container on a cluster node cannot open a new
connection to a host address (nothing Manifold runs does), and Docker
older than 28.0, where an L2 neighbour can reach ports published to
127.0.0.1 through the forward path, is exactly as exposed as on a single
instance (unchanged by this phase; the image's Docker version is
unverified). If ufw is enabled on an image, its own drops win over these
accepts; the mesh check would then show the pairs unreachable.

### Bringing the mesh up

**Decided.** The per-cluster reconciler drives it.
`Orchestrator.sweep_cluster` derives the cluster's status, then
`_mesh_tick` decides without awaiting: once every node's launch is active
and its managed connection is up, `mesh_state` goes from pending to
`configuring` (with `mesh_started_at`) before anything is awaited, and the
bring-up and check run as their own task, one per cluster, so a slow node
never holds up the telemetry tick. Until proven, the check repeats every
`clusters.mesh_retry_seconds` (30). After `clusters.mesh_timeout_seconds`
(900) from `mesh_started_at` the mesh is `degraded`; it keeps being
checked, so an owner who opens the UDP port later gets `ready` without
doing anything else. A node that is not connected past the timeout makes
the mesh degraded with that reason. The mesh stage never terminates
anything; teardown stays with a person or the idle sweep's guarded path.
A teardown stops the mesh task first and forgets the cluster's keys. A
ready mesh is not checked again in this stage.

**WireGuard.**
- Each node's `ip -j route` and `ip -j addr` are read first. The block is
  the cluster's recorded `mesh_cidr` if it is still clear (a re-run after a
  restart rewrites the nodes in place), otherwise the first /24 in
  `clusters.wireguard_supernet` (10.77.0.0/16) that no other live cluster
  holds and that meets nothing on any node; whatever a node already uses
  is avoided and the next block tried. A node whose routes cannot be read
  stops the choice: an unread route might be the one the mesh would take.
  A route that covers the whole supernet is named in the reason.
- Keys are made on the backend (`ClusterMeshKeys`) and held in memory
  only: never SQLite, a log, an audit row, a response or an exception.
  They are dropped when the mesh is proven ready and on teardown. A
  backend restart loses them on purpose: the next pass makes new keys and
  rewrites every node, which converges every node whatever state each was
  left in (tested: new keys on both nodes, the block kept).
- Per node, in order: the firewall's member set is filled (so the first
  handshake is admitted), the config is delivered, and
  `wg-quick@wg-manifold` is enabled and restarted through systemd.
  Delivery stages the config with `sftp_write_private` (0600 at create,
  O_EXCL) under `/tmp/manifold-wg-<cluster>-n<rank>.conf`, installs it with
  `sudo -n install -m 600 -o root -g root` into
  `/etc/wireguard/wg-manifold.conf`, and removes the staged copy in a
  `finally` whose removal is its own shielded task: a cancel is held back
  until the `rm` is done (bounded by the command timeout), then re-raised.
  A removal that could not run (the link dropped) is remembered and
  retried by the next sweep once the node answers; every pass also starts
  by removing any `/tmp/manifold-wg-*.conf` the login user left (after a
  restart nothing is remembered). A staging failure is reported by the
  exception's type only, because an exception's own message could carry
  the bytes it was writing (tested with one that does).
- Endpoints are the nodes' public addresses (the cluster node's recorded
  `ip`). Peers are exactly the other members.

**Tailscale.** The mesh is its own axis, separate from the connection
mode, which still differs only in the dial target: a node of a
tailscale-mesh cluster gets the Tailscale block whatever its connection
mode, under its deterministic hostname (the create name, which is the
node name on Lambda and GCP; Shadeform still renames). Each node's tailnet
address comes from `tailscale ip -4` through cluster_mesh's parser, never
from an assumed DNS name, and anything outside 100.64.0.0/10 is refused
before it can reach the member set. The auth key is no longer traced into
the world-readable init log (`set +x` around `tailscale up`); it still
sits in the provider's stored user data, which is unchanged. A key with a
quote or control character is refused rather than written into a root
script.

### What "ready" means

Ready only when all of these hold, on every node:

- every ordered pair is proven over the mesh (`verify_mesh_connectivity`,
  strict defaults: WireGuard needs a reply plus a recent handshake with the
  planned key; Tailscale needs the node's own reported address and a
  direct path, so a DERP relay is `relayed`, not ready);
- the host firewall is read back with `nft -j list table inet
  manifold_cluster` and judged (`cluster_firewall.check_firewall`): the
  table exists; its input chain is a filter on the input hook with policy
  drop; every accept rule is one of the kinds above and the five that
  matter (loopback, replies, sshd, the mesh port, the member rule on this
  mode's interface) are present; no rule Manifold could not have written
  (a jump, a log, a range) sits in the chain; the member set is exactly
  this cluster's members; the unit is enabled; nftables.service is masked.
  The checker tolerates nft's printing differences (counters, a printed
  protocol dependency, a list or a set on the right), not their meaning;
- the listener audit (`sudo -n ss -Hltunp`) was READ. It is not judged:
  the firewall is what confines, and the report lists every listener
  reachable off the box and which of them the firewall admits from the
  public network (TCP 22, the mesh port, the DHCP client ports);
- the fabric probe (sysfs RDMA ports and `ip -j link`) was read, and each
  node's NCCL interface is recorded (`cluster_nodes.nccl_interface`, the
  bare name; the route also returns `=wg-manifold` for NCCL and the plain
  name for Gloo). A detected RDMA fabric is reported, with the fact that
  NCCL would use it unless `NCCL_IB_DISABLE=1`.

The WireGuard dump is redacted on the node before it comes back: an awk
step replaces the private key with "(none)" and each preshared key with a
fixed placeholder that only says "one is set", so no key ever travels back
to the backend. cluster_mesh's parser reads that unchanged.

`derive_cluster_state` already made a multi-node cluster active only on
mesh `ready`; while the mesh is configuring the cluster stays provisioning
and its `status_detail` now carries the last check's reasons.

### When a cloud firewall is in the way

Manifold never edits cloud firewalls (the owner's decision). A WireGuard
pair whose ping got no reply, or whose handshake never completed, gets a
`fix` naming the UDP port and both nodes' public addresses, and the
cluster's `mesh_error` leads with one instruction, worded for the
provider: Lambda's firewall admits only TCP 22 and ICMP by default; GCP's
default network drops inbound UDP from external addresses. A relayed
tailnet path gets the same kind of hint for UDP 41641. GET
`/clusters/{id}/mesh` carries it as `cloud_firewall` (port, provider,
addresses, pairs, instruction).

### The route and the tool

`GET /clusters/{cluster_id}/mesh` is a viewer read (in
`auth.ROUTE_ROLES`): mesh mode, interface, block, port, state and error,
per node its mesh address, NCCL and Gloo interface names, state, error,
firewall check, listener summary and fabric, per pair the verdict, and
`firewall_ok` / `listeners_read`. Before any check, `pairs`,
`firewall_ok` and `listeners_read` are null, not an empty list or false.
No key material is stored, so none can be served. The last check's
findings are stored as JSON in `clusters.mesh_report` and kept out of the
generic cluster reads. The MCP tool `get_cluster_mesh_status` is one HTTP
call to that route.

### Schema

`clusters` gains `mesh_port` (recorded at launch: the boot firewall admits
exactly that port, so a later config edit never splits a running cluster's
firewall from its mesh), `mesh_started_at`, `mesh_checked_at` and
`mesh_report`, through the same idempotent Phase 118 migration.

### Rollout: multi-node ships off

**Decided (the owner's call).** `clusters.max_nodes` is 1 in config.yaml
and as the code default (`DEFAULT_CLUSTER_MAX_NODES`). The code and its
tests support 8, and every multi-node test sets it explicitly.
config.yaml explains how to raise it: one live 2-node run whose
`GET /clusters/<id>/mesh` reports ready, then raise it.

### Smaller things

- `cryptography` is now declared in `backend/pyproject.toml`
  (`>=49.0`; 49.0.0 stays locked). `uv lock --offline` could not resolve
  (the local cache lacks metadata for other Python and platform splits).
  `uv run`, which the test command needs, re-locked by itself: the diff is
  two lines that only declare the dependency on the project, no version
  changed, and `uv lock --locked --offline` confirms it is consistent.
- The GPU guide's multi-GPU note no longer says Manifold does not connect
  separate machines: it says clusters exist, are off by default, and need
  a proven mesh before the machines work together (its test pins that, and
  that the old claim is gone).
- Mesh reasons say "rank N", as cluster_mesh's verifier does; the status
  derivation from stage 1 still says "nN".

### Not done, not verified

- Nothing here has run on a real cloud. The nft JSON the checker reads is
  written from libnftables' documented format, not captured from jammy's
  or noble's nft; the `ss`, `ip -j`, ping, `tailscale ping` and wg dump
  formats come from the tools' documentation and source. The first live
  2-node run is the test of all of it, which is why multi-node ships off.
- Whether Lambda On-Demand instances can reach each other at all, whether
  Lambda's firewall is stateful for UDP, Lambda's kernel (wireguard.ko)
  and Docker versions, and whether their images ship ufw enabled.
- A ready mesh is not re-checked; a node that reboots or loses its table
  later is not noticed by this stage. The serving stage should re-check
  before dispatching distributed work.
- The dashboard does not show the mesh, and its cluster launch form still
  says separate machines are not connected (it still launches one).
- CONTRIBUTING.md carries a copy of the hard rules that still has the old
  sentence; it names CLAUDE.md as the authoritative copy.
- Templates, the serve route, `VLLM_HOST_IP`/`SGLANG_HOST_IP`,
  `NCCL_IB_DISABLE`, the Ray token and group dispatch are the next stage.

## 2026-12-11 - Phase 118: distributed runs across a cluster's nodes (stage 2b)

Stage 2b runs work across the nodes of a multi-node cluster whose mesh
stage 2a proved: one model served across every node, a Ray cluster, or a
DeepSpeed training run. New: the `network: mesh` template mode and its
`cluster` block (templates.py, run_capsules.py), cluster groups (tasks
`group_id`/`group_rank`/`group_role`, `Database.create_task_group`,
`cluster_jobs.py`), the dispatcher's whole-group pick, pre-start re-check
and sibling stop, the mesh guard (`Orchestrator.guard_mesh_task`,
`cluster_group_plan`, `recheck_mesh`, `mesh_stage.recheck_node`), the
serving compiler's node dimension, `POST /clusters/{cluster_id}/serve`
and `POST /clusters/{cluster_id}/jobs` (both operator), `GET
/run-capsules?group_id=`, the MCP tools `serve_on_cluster` and
`run_on_cluster`, and the four cluster templates rewritten (one new:
`sglang-cluster`). Tests: `tests/test_cluster_groups.py`. Nothing here has
run on a real cloud, and multi-node still ships off (`clusters.max_nodes:
1`).

### Where the research overrides the brief

Checked against the runtimes' own source at the versions current today
(groundwork and its two skeptic passes). Each item below is what the code
does instead of what the brief said.

- **vLLM across nodes uses vLLM's own multi-node mode, not Ray.** The brief
  asks for `--distributed-executor-backend ray`. The template instead runs
  `vllm serve` on every node with `--distributed-executor-backend mp
  --nnodes N --node-rank R --master-addr <node 0's mesh address>
  --master-port 29501`, and every node but node 0 with `--headless`
  (documented in vLLM v0.35.0, `docs/serving/parallelism_scaling.md`, and
  read in `vllm/engine/arg_utils.py` and `entrypoints/cli/serve.py`).
  Reasons, in order of weight:
  1. The `vllm/vllm-openai` image no longer contains Ray (vLLM PR #36170,
     merged 2026-03-09). Ray would have to be pip-installed at every
     container start: an unpinned download on every node, a version that
     must match on every rank, and minutes of start-up.
  2. Ray 2.61 refuses `ray start --head` without an auth token, and every
     node must present the same one.
  3. Ray adds five kinds of listener that bind every interface (GCS,
     raylet, object manager, the core-worker port range, agent gRPC); the
     MP mode adds one (the torch rendezvous store on master_port), plus
     the message queues, which bind `VLLM_HOST_IP`.
  The firewall confines either; fewer listeners and no second runtime is
  the smaller surface. The image is pinned to `vllm/vllm-openai:v0.35.0`,
  the version these flags were read in.
- **`VLLM_HOST_IP` and `SGLANG_HOST_IP` are this node's mesh address on
  every node.** Without them vLLM's and SGLang's message queues bind the
  default-route (public) address. The dispatcher sets both on every mesh
  container, and the vLLM and SGLang bootstraps set their own again from
  their parameters.
- **SGLang 1.0:** `--dp-size` above 1 with more than one node is rejected
  ("multi-node data-parallel replicas are not supported"), so the template
  offers `--attn-dp-size`; `--enable-ep-moe` does not exist, so it offers
  `--ep-size`; `--tp-size` is spelled out (the docs' `--tp` works only as
  an argparse abbreviation). `--host 127.0.0.1` is passed although it is
  SGLang's default. The `lmsysorg/sglang` tag floats (no version tag was
  checked); a cluster group pins every node to the digest the registry
  reports (below).
- **Ray 2.61 needs a token.** The brief's ray-cluster had none and would
  abort. A fresh token is made per run (below).
  `RAY_enable_metrics_collection=false` removes the Prometheus exporter,
  one more all-interface listener. The image is pinned to `rayproject/ray:2.61.0-gpu`. On one
  machine Ray now binds loopback only (`--node-ip-address=127.0.0.1`).
- **Binding to the mesh address does not confine a socket to the mesh**
  (stage 2a): the host firewall keyed on the input interface does. Mesh
  containers therefore share the node's network namespace and the
  firewall confines them; no template claims more than that.
- **A "100." prefix is not a tailnet check.** Every mesh address parameter
  goes through `cluster_mesh.require_mesh_ip` in the backend: WireGuard,
  inside this cluster's /24 at that rank's own address; Tailscale, inside
  100.64.0.0/10 AND equal to the address that node itself reported to the
  mesh stage. Then it must also equal the address stage 2a recorded for
  that rank.
- **NCCL_SOCKET_IFNAME takes `=wg-manifold` (exact name); GLOO_SOCKET_IFNAME
  the plain name.** `NCCL_SOCKET_FAMILY=AF_INET` because tailscale0 also
  carries IPv6. `NCCL_IB_DISABLE=1` unless the run allows a fabric (below).
- **DeepSpeed uses static rendezvous** (`--rdzv_backend=static`, torchrun's
  default, said out loud): the c10d backend adds a second rendezvous store
  on a random port and advertises the machine's hostname.

### `network: mesh` and the `cluster` block

**Decided.** A template declares `network: mesh` and a `cluster` block
naming which of its parameters carry the facts the backend fills in per
node: `rank` (required), `node_count`, `mesh_ip`, `head_mesh_ip`,
`mesh_interface`, `role`, and the caller-set option `allow_rdma`. Each must
name a declared parameter of the right type with a default, and rank, node
count and role must default to their one-machine values (0, 1, "head"), so
the template still runs on one machine with nothing set.

- **Who may save one: an admin** (the `secret_env` gate). Its command runs
  with the host's network stack on a cluster node, beside the mesh and the
  distributed runtime's listeners. Bundled files and frozen capsule specs
  are not re-judged.
- **Host networking only for a cluster group member** on a node of a
  cluster whose mesh is ready (the dispatcher's `mesh` argument to
  `render_docker_command`). The same template queued on its own runs
  bridged, ports published on 127.0.0.1, exactly as the four cluster
  templates always ran on one machine, and the mesh guard holds its
  parameters to one machine (rank 0, one node, role head, no mesh
  address). This keeps single-machine vllm-cluster, ray-cluster and
  deepspeed-cluster working; what is gated is the host networking, which
  is never given to anything but a group member on a ready mesh. The
  container is told which (`MANIFOLD_NETWORK=mesh` or `bridge`): bridged,
  a server binds the container's 0.0.0.0 (only docker's loopback publish
  reaches it); on the mesh it binds 127.0.0.1 itself. Anything else
  defaults to 127.0.0.1, which fails safe (unreachable, never exposed).
- **Ports are rank-aware.** `resolve_ports` returns nothing for a rank
  other than 0, so a worker has no served port: no endpoint that never
  answers (which the idle sweep would read as "loading" forever), no port
  slot held. Under mesh networking the head's ports are not published
  (there is nothing to publish to under host networking): the server
  binds 127.0.0.1 itself, and the port is still its served port for the
  gateway, the idle sweep's "loading" check and the collision checks.
- **Shared memory: `--shm-size 32g` and `--ulimit memlock=-1`**, not `--ipc
  host`. NCCL and PyTorch move tensors through /dev/shm and docker's 64 MB
  stalls them; vLLM's multi-node script uses 10.24g, SGLang's docs 32g. A
  tmpfs size is a ceiling, not memory taken. `--ipc host` would share the
  host's IPC namespace with the container.
- **The dispatcher sets the mesh environment on every mesh container**
  (`mesh_environment`), after the template's own env so its values stand:
  the mesh address as `VLLM_HOST_IP`/`SGLANG_HOST_IP`/`MANIFOLD_MESH_IP`,
  the NCCL/Gloo interface variables, `NCCL_IB_DISABLE=1`, and
  `MANIFOLD_ROLE`. A template cannot forget one.
- **A fabric is opt-in and recorded.** `allow_rdma_fabric` (a template
  parameter, so frozen in every member's capsule) leaves
  `NCCL_IB_DISABLE` unset and says so in the member's log; bulk NCCL
  traffic on InfiniBand/RoCE does not cross the encrypted mesh. Off by
  default.
- The capsule spec, the rendered preview and `to_api` carry `network` and
  `cluster` only when set, so no existing capsule hash moves.

### Cluster groups

- **One transaction.** All N tasks and their N run capsules are written by
  `Database.create_task_group`, or none are. Ids are made first
  (`new_task_ids`) because each capsule's `group` block names the group,
  the cluster, its own rank and role, and every member's task and capsule
  id, and a capsule is immutable once written.
- **The image.** Every member gets the same image reference. The registry
  is asked once at submission (`ImageCheck.digest`, the
  `Docker-Content-Digest` it answers with); when it answers, every
  member's frozen spec is pinned to `repo@sha256:...`, so no node can pull
  a different build (every rank needs the same vLLM, SGLang, torch and
  Ray). When it does not, the tag is kept and the group block says
  `image_digest: "not captured"`.
- **One distributed workload per cluster.** A group is refused while any
  task runs on, or is queued for, one of the cluster's nodes, and the
  dispatcher never starts a second group there. Two would claim the same
  GPUs and the same rendezvous ports.
- **The caller does not set the facts.** Rank, node count, mesh addresses,
  interface and role are filled in from the cluster's recorded mesh; a
  request that sets one is refused (422), because an address someone
  typed is exactly what the mesh guard exists to keep out.
- **Checked at enqueue and again at dispatch** (`guard_mesh_task`), on
  every path into the queue (POST /tasks, replay, Autopilot, chat tools,
  the group routes), audited when it refuses (`mesh_task_refused`).
- **Taken whole.** The pick takes every member in one tick or none: every
  node connected, not provisioning, not auto-owned, free, its cluster
  active with mesh_state ready.
- **Re-checked before it starts.** Stage 2a never re-checks a ready mesh.
  Before a group's members start, one gate per group re-reads every
  node's host firewall (judged exactly as the mesh check judges it) and
  pings every other node's mesh address (`recheck_node`). A failure marks
  the mesh degraded, with the reason on the cluster and the node, and the
  members stay queued with the reason in their logs; the mesh stage then
  re-proves it (for WireGuard with new keys, which is safe here: nothing
  runs on a cluster about to start a group), and the group starts once it
  is ready again. The WireGuard handshake is not re-proved here: the
  planned public keys are dropped once a mesh is ready (stage 2a), and a
  reply over the mesh interface from a member address the firewall admits
  is the evidence available.
- **Stopped together.** When a member does not succeed (image check,
  secret delivery, the mesh guard, GPU preflight, a non-zero exit, a
  cancel), and when any member of a SERVER group ends at all, its
  siblings are stopped: queued ones settle at once (a dispatch still in
  its pre-start checks is cancelled first), running ones get the same
  `docker rm -f` cancel uses and settle with "stopped: cluster group ...".
  A batch rank that succeeds leaves the others alone (training ranks
  finish together). The member that ended first carries the notification.
- **Never replayed alone.** Replaying one member's capsule is refused
  (409): half a program on a mesh whose addresses may have changed. The
  group runs again from its route.
- **Untargeted jobs never land on a node of a multi-node cluster.** A job
  aimed at one by id still runs there: that was asked for by name. A
  one-node cluster keeps today's behaviour (it has no group to disturb).
- **A cancel during the pre-start checks now stops the dispatch.** Found
  while building the group stop: `cancel_task` on a queued task that the
  dispatcher had already picked settled it, but the dispatch carried on
  and marked it running. It now cancels the in-flight dispatch, and a task
  already settled is never marked running. This applies to every task.

### The Ray token

Made by the dispatcher (`secrets.token_hex(32)`), one per run, shared by
every member of a group, and delivered as `RAY_AUTH_TOKEN` through the
member's 0600 env-file, the path HF_TOKEN takes. It is never on a command
line (Ray's docs: never), in a capsule, a log, a task row, the audit log,
SQLite or a reply (tested against all of them). The in-memory copy is
dropped once every member has built its env-file. `RAY_AUTH_TOKEN` is on
the secret_env allowlist; it is never read from `.env`.

### POST /clusters/{cluster_id}/serve and the compiler's node dimension

- **The cluster is one machine to the compiler**: `HardwareOption.nodes`,
  with per-node GPUs and memory. Tensor parallel inside a node (the GPUs of
  one node), pipeline parallel across nodes (one stage per node), as vLLM's
  and SGLang's docs advise: TP exchanges activations every layer, which a
  socket mesh between machines makes very slow. When the attention heads
  do not divide a node's GPUs, TP is the largest size that divides both
  and each node holds several pipeline stages, so TP x PP is still every
  GPU. More stages than layers is refused.
- **Memory across every GPU** (`compute_memory_budget(pipeline_parallel=)`):
  usable memory and per-GPU overhead count TP x PP GPUs; the KV cache is
  sized as before (each stage keeps only its layers' cache). The plan's
  hourly cost is node count x the node price.
- **Not planned across nodes:** llama.cpp (one machine; refused), online
  fp8 quantization and runtime LoRA (no such parameter in the cluster
  templates), SGLang expert parallel (left at 1; `--ep-size` is there for
  a caller who knows its model).
- **The gateway needs no registration.** The head is a running server task
  with a served port on a connected instance, so
  `serving.list_serving_endpoints` already lists it, and `/v1/models`,
  `/v1/chat/completions`, `/v1/messages` and `/v1/responses` route to it
  through the managed SSH forward to 127.0.0.1 on node 0 (tested end to
  end). A `registered_endpoints` row would outlive the task.
- **`POST /clusters/{cluster_id}/jobs` is added** beside it: ray-cluster and
  deepspeed-cluster need a way to run as a group, and /serve only plans
  vLLM and SGLang. Same guards, same group machinery, the caller's own
  parameters.

### Smaller things

- Two existing tests were changed on purpose
  (`test_ray_cluster_rendered_argv_starts_a_head`,
  `test_ray_cluster_lets_ray_count_the_gpus`): the ray-cluster bootstrap
  now refuses to start without a delivered token, so they set one, and the
  first now also pins that one machine binds loopback.
- The mock SSH connection now ends a mock server's stream when it is sent
  `docker rm -f` for it (exit 137, as docker does), and keeps a mesh server
  (`MANIFOLD_ROLE=server`, nothing published) running like a published
  one. Mock mode can show a group being stopped.
- `estimates.DEFAULT_MINUTES["sglang-cluster"]` is None (a server).
- vllm-cluster's old `head_ip` and `ray_port` parameters are gone
  (`head_mesh_ip`, `master_port`); ray-cluster's `head_ip` is now
  `head_mesh_ip`. A capsule frozen with the old names still replays its
  own spec.

### Not done, not verified

- Nothing here has run on a real cloud. Not checked on hardware: vLLM's
  multi-node MP mode over a WireGuard or tailnet interface; NCCL over
  `wg-manifold`/`tailscale0` at all (one user report, NVIDIA/nccl #1606);
  whether `--shm-size 32g` is enough for 8 GPUs per node; SGLang's PP
  across nodes; that `vllm serve --headless` accepts the API-only flags
  the template passes every rank; that the Ray worker's wait-then-join
  works through Ray 2.61's token check.
- Every node downloads the model into the same
  `{persistent}/cache/huggingface` at once when a filesystem is attached. That relies on
  huggingface_hub's file locks on the provider's NFS, which nobody has
  checked; a per-node cache would avoid it at the cost of N downloads.
- The gateway does not check that every member of the head's group is
  still running before routing; the group stop takes a broken group's
  head down, which removes its endpoint.
- A member whose node cannot be reached when its group is stopped keeps
  running, and says so in its log; the idle sweep and a person can still
  end it.
- The dashboard shows none of this (no group view, no serve form), and
  CLAUDE.md's layout list does not name `cluster_jobs.py`.

## 2026-12-11 - Phase 118: review repair pass (a stop that lands before the container, firewall_ok, zero-node workspaces)

Three findings from the Phase 118 review, each confirmed in the code and
by a reproduction before anything changed, and five of the eight nits.
Each fix has a regression test that was checked to fail without it (the
fix disabled, the test run, the file restored byte for byte). Nothing
here has run on a real cloud; multi-node still ships off
(`clusters.max_nodes: 1`). The research corrections recorded in the
stage 2a and 2b entries (all-interface binds, the dedicated nft table and
masked nftables.service, `VLLM_HOST_IP`/`SGLANG_HOST_IP`, SGLang 1.0's
flags, Ray 2.61's token, `NCCL_SOCKET_IFNAME` taking `=<name>`,
`NCCL_IB_DISABLE`,
100.64.0.0/10, the owner opening the UDP port) are unchanged and still
override the brief.

### A stop that lands before a member's container exists (confirmed)

**Found.** `_run_task` read the task's status for the last time before
`mark_running`. After it, the dispatch still awaited the first-job GPU
probe (up to `gpu_ready_timeout_seconds`, 180 s), the secret env-file
delivery and, on a boot-race retry, a 20 s wait, and checked nothing
before `docker run`. A sibling that failed or was cancelled in that
window stopped the group: the member, already `running`, got the
`docker rm -f` / `pkill` stop, which found no container and no wrapper,
and then started its container anyway, after its group was gone. A
headless vLLM worker, a Ray worker or a torchrun rank then waited for a
head that no longer existed; a deepspeed rank is a batch task, so it also
pinned its node against the idle sweep and deferred the cluster ceiling.
The same hole existed for any task cancelled during its GPU probe
(`cancel_task` on a running task); the container started after the
cancel and was labelled "cancelled by user" only when it ended.

**Decided.** A stop asked for a task (`_group_cancel` or
`_cancel_requested`, or its row settled elsewhere) is honoured at the
start: `_stop_reason` is read right after the GPU probe (before any
secret is delivered) and again at the top of each attempt in
`_run_attempts`, synchronously, with nothing awaited between that read
and the command being sent. A member caught there is settled through the
funnel ("stopped: cluster group ..." or "cancelled by user", with a "not
started on ..." log line) and never starts. The GPU probe's wait also
ends early once a stop is asked (the instance is not marked ready).
"Stopped together" (stage 2b) now holds for a member in that window.

**Why this closes it.** A stop sent after that last read travels on the
same SSH connection as the command, behind it; sshd handles one
connection's channel requests in order, so the stop's `pkill` runs after
the command's shell (whose command line it matches) has been started, and
`docker rm -f` finds the container if it exists. Not verified against a
real sshd: a forked session child that has not yet exec'd its shell when
`pkill` scans would not match. The remote alternative, a stop marker the
wrapper checks before `docker run`, was not taken: it changes the wrapper
every job runs under, for a window that ordering already closes in
practice.

**Tests** (`tests/test_cluster_groups.py`): a member stopped during its
GPU probe never starts (vllm-cluster and deepspeed-cluster, entered by
cancelling the head; nothing is left running, so nothing pins a node);
the same with the head's container failing at once; a stop between the
two boot-race attempts; a single task cancelled during a GPU probe that
never comes ready stops waiting at once. The waits in these tests are
bounded, so a regression fails instead of hanging.

### `firewall_ok` said false for "could not be read" (confirmed)

**Found.** `mesh_status_payload` returned `all(state == "ok")` once every
node had an entry, so a node whose firewall could not be read
(`unknown`: sudo refused, nft timed out, output not JSON) beside a good
one gave `firewall_ok: false`, a definite claim that a firewall was
wrong, against its own docstring and the "truthful or absent" rule.
Readiness was not affected (it already required `firewall.ok` on every
node).

**Decided.** `firewall_ok` is true when every node's firewall was read and
judged right, false when at least one was read and judged wrong
(`failed`, a fact whatever the others say), and null otherwise.
`listeners_read` keeps its meaning: false when a node's audit was not
read is itself a fact about the reading.

**Also decided (the secondary point).** `check_firewall` now keeps "could
not be read" apart from "read and wrong": a table that is right in every
respect beside unit states nobody could read (`systemctl is-enabled`
gave nothing) is `unknown`, not `failed`; the same unreadable units beside
a wrong table is `failed`. Neither is ok, so readiness still fails
closed. The test that pinned `failed` for that case was changed on
purpose.

### A pre-118 workspace with no node could never be torn down (confirmed)

**Found.** Before this phase, `launch_cluster` wrote the cluster row and
then called `request_launch`; a refusal left the row `failed` with no
`cluster_nodes` row. `terminate_cluster` on such a row (the dashboard
shows Terminate for any status but terminated, MCP passes any id) stamped
the teardown, had no node to report, and `derive_cluster_state` fell
through to `_live_cluster_status(total=0)`, which answers provisioning.
The workspace with no machine read "provisioning", joined the sweep for
good, and every later teardown answered `terminated: false`.

**Decided.** A cluster with no node row is decided first: terminated
once a teardown is asked for ("no node was ever recorded for this
cluster, so there was nothing to take down"), failed otherwise. The new
launch path writes the cluster and its nodes in one transaction, so only
pre-118 rows have this shape. Such a cluster holds no machine Manifold
knows of: if an old launch row did exist without its node row, it is
tracked as an ordinary instance, outside the cluster.

### Nits fixed

- **Cloud-firewall blame.** `_mesh_fix` named the cloud firewall for every
  unreachable WireGuard pair, including one whose handshake was recent,
  which proves UDP already crosses it. It now does so only when the dump
  says the handshake did not complete ("no recent handshake"); an
  unreadable dump blames nothing. Test: a pair whose host member set lost
  a node, with the cloud firewall open, gets no `cloud_firewall`, no
  `fix`, and the member-set reason.
- **`busy` on a cluster node held by another.** `_judge_clusters` noted
  the nodes it had judged idle as `cluster_active` with `busy: true`.
  `busy` is the node's own work, which was idle: it is now false, like
  `keep_alive`; the state and reason still say what holds the cluster.
- **The on-node redaction was never run by a test.** A test now runs the
  probe's own awk (the part of `WG_DUMP_PROBE` after `wg show ... dump |`)
  over a raw dump holding a real private key and real preshared keys,
  checks that none comes back, that "(none)" stays "(none)", and that
  cluster_mesh's parser reads the result. Skipped only where no awk
  exists. The fix is in the tests; the shipped awk was already right.
- **The Ray token check read only the main SQLite file.** The database
  runs in WAL mode, so the test now reads the main file and its `-wal`
  and `-shm` files.
- **A model too big for a cluster got single-machine advice.** The
  compiler's cluster branch ("a bigger cluster, a quantized variant or a
  shorter context") could never be reached: a cluster is always planned
  with `require_fit=False`, whose branch came first and said "plan without
  instance_id / instance_type". The cluster branch now comes first.
- **A group a restart cut in half.** A backend restart (or
  `Dispatcher.stop`) between one member's `mark_running` and another's
  left a member running and a member queued: the pick wants every member
  queued, and no member had settled, so nothing ever started the one or
  stopped the other. `_stranded_group` now recognises it (a member
  running, a member queued, no member dispatching in this process, which
  a running dispatcher never shows: every member of a picked group holds
  a dispatch until it settles), settles the queued ones ("not started")
  and stops the running ones, once each running member's node is
  connected, so the stop is not lost to a connection still coming back.
  Tested, with a healthy group mid-dispatch shown not to qualify.

### Found and not fixed

- **The listener audit is read, not judged** (nit). Owner decision 1 says
  "a check of listeners and firewall rules must pass"; the code requires
  the audit to be read and reports what the public network can reach,
  but does not judge which process owns TCP 22, the mesh port or the
  DHCP client ports. Judging needs the process names `ss` prints on the
  providers' images, which nobody has captured, and a wrong guess would
  block a working cluster. Left for the owner and the first live run;
  the firewall, which is judged, is what confines.
- **SGLang worker ranks bind 127.0.0.1:{port} on their node** (nit,
  confirmed in `templates/sglang-cluster.yaml`: every rank gets
  `--port`), but `resolve_ports` gives worker ranks no port, so the
  collision checks do not see it. A server aimed by id at that worker
  node on the same port is admitted and then fails at bind (loopback
  only: nothing is exposed). The stage 2b sentence "a worker has no
  served port ... no port slot held" is true of the served port and not
  of what the worker binds. A fix needs a "held but not served" port
  kind through `serving.occupied_ports` and the dispatcher's slots.
- **A stop that cannot land is still one-shot.** Unchanged from stage
  2b: a member whose node cannot be reached when its group is stopped,
  or whose stop task is cancelled by a shutdown, keeps running and says
  so in its log; nothing re-sends the stop after a reconnect. The
  restart case above is the one exception now handled.

### Not verified

- The ordering argument for the last instant before `docker run` (above)
  against a real sshd and asyncssh.
- Everything the stage 2a and 2b entries list as not verified still
  stands.

## 2026-12-11 - Phase 118: review round two

Three findings from the second Phase 118 review, each reproduced on the
unfixed tree before anything changed, and ten of the twelve nits. Each
code fix has a regression test that was checked to fail without it (the
fix disabled, the test run, the file restored byte for byte); the docs
and the dashboard copy have none. Nothing here has run on a real cloud;
multi-node still ships off (`clusters.max_nodes: 1`). The research
corrections in the stage 2a and 2b entries still override the brief.

### A stop left the job's stream open (confirmed)

**Found.** The stop (`docker rm -f manifold-task-<id>; pkill -f
'[m]anifold-task-<id>'`, used by `cancel_task` and by a cluster group's
stop) also SIGTERMs the job's wrapper shell: the pattern matches the
`--name manifold-task-<id>` in that shell's own command line. The wrapper
kills its `tail -F` of the job log only at its normal end, so a wrapper
killed outright left the tail running. The tail still held the SSH
session's stdout, sshd keeps a session channel open until every holder of
that stdout has closed it, and `_stream_run` never saw the stream end. The
stopped task stayed `running` for as long as the backend ran. For a
cluster group the cascade sends this stop with nobody asking: a rank that
failed left its siblings `running`, the group stuck in `_group_stopping`,
and a batch rank (deepspeed-cluster) pinned its node against the idle
sweep and the cluster ceiling, so every node kept billing. A second
cancel could not help (the tail's command line does not match). The same
held for cancelling any running job on main. The mock SSH connection hid
it: it ended a stream on `docker rm -f` by fiat. The round one entry's
argument for the last instant before `docker run` relied on exactly the
kill that orphaned the tail.

**Decided.** The wrapper traps TERM (`trap 'kill $TAILPID 2>/dev/null;
exit 143' TERM`, set just before the tail starts): a stopped wrapper takes
its tail with it and exits 143 (128 + SIGTERM), so the stream ends and the
task settles through the funnel ("cancelled by user" or "stopped: cluster
group ..."). The trap runs once the wrapper's current `sleep 2` returns.
The stop itself is unchanged, now one function (`stop_task_command`) for
both callers, so the pkill still stops a job whose wrapper has started and
whose `docker run` has not. Making the pkill miss the wrapper instead
(anchoring it on `^docker run`) was not taken: it reopens that window.
GNU tail's `--pid` was not taken either: BSD tail has no such option, so
the real-shell tests could not run it.

**What changes for a reader.** A stopped or cancelled running job now
records exit code 143, the wrapper's, where the mock used to say 137. Its
error says why ("cancelled by user", "stopped: ..."). The mock now ends
the stream with 143 too.

**Tests.** `tests/test_cancel.py` runs the REAL wrapper and the REAL stop
in bash, with a stand-in docker on PATH and a pipe where the SSH channel
would be: the stream ends with 143 and no process is left on the log; and
`cancel_task` on a running job streamed that way settles it. In
`tests/test_cluster_groups.py`, rank 1 of a deepspeed group fails and rank
0, streaming its real wrapper, settles as "stopped: cluster group ...",
with nothing left running and the group out of `_group_stopping`. Each
test kills everything it started (a session per streamed command), so a
regression fails within 15 s instead of leaving a stray tail. Also run,
outside the suite: the reviewers' scratch reproduction through a real
OpenSSH sshd on 127.0.0.1 with the project's asyncssh client; the stream
now ends with 143, and the group member settles.

### An untargeted deploy chose a node of a multi-node cluster (confirmed)

**Found.** Stage 2b keeps untargeted work off a node of a multi-node
cluster, in the dispatcher's pick. The serving planner had no such rule:
`/models/plan` and `/models/deploy` with no instance named listed every
connected instance, ranked an existing box that fits first, and the
deploy queued its server with `target_instance_id` set to the node it had
chosen. The dispatcher then took that as a job aimed at the node by name.
The server took GPUs the cluster's distributed run needs, and the
cluster's own `/serve` and `/jobs` were refused as busy. A queued group
whose head looked idle to the planner could even share its GPUs with the
deployed server.

**Decided.** `_existing_options` skips such a node unless it is the one
asked for (`instance_id` / `target_instance_id`), and lists it under
`skipped_instances` with the reason and the cluster's `/serve` route. One
rule for both: `Dispatcher.multi_node_cluster_of()`, which the pick now
uses too. A deploy aimed at a node by name still runs there.

### /clusters/{id}/serve planned a cluster as idle (confirmed)

**Found.** `_cluster_option` planned the cluster as idle because
`cluster_group_plan` had refused a busy one, but that refusal counted only
Manifold tasks. A registered endpoint or an unsettled detached run on any
node, or a fresh telemetry sample showing GPU memory held on one, left
the plan saying "fits" with every GPU's memory counted. The ranks would
have failed at load beside that memory. The single-machine planner treats
all of these as occupants ("never planned as if it were empty").

**Decided.**
- `_cluster_occupants` (orchestrator) also counts registered endpoints
  and unsettled detached runs on every node, so `/serve` and `/jobs`
  refuse them as they refuse a task (409, each named, with what to do).
- `/serve` refuses (409) when a fresh sample on any node shows at least 1
  GiB held on its busiest GPU (`_cluster_memory_held`, the single-box
  rule, mock mode's drawn telemetry excepted). A single box is planned
  around such memory with a lower memory share for the server. A cluster
  plan sets none: vllm-cluster has no such parameter, and the compiler's
  cluster mapping does not lower sglang-cluster's `mem_fraction_static`.
  So the answer is a false "no", never a false "fits". No sample, or a
  stale one, is not evidence and does not refuse.

### Nits fixed

- **`firewall_ok` after a failed re-check.** `recheck_mesh` marked the
  mesh degraded but left the stored report, so `GET /clusters/{id}/mesh`
  said `firewall_ok: true` beside a node whose table the re-check had just
  found gone. `mesh_stage.recheck_node` now returns its firewall reading
  with its reasons (`NodeRecheck`). A failed re-check writes every node's
  reading into the report, and the payload's new `firewall_rechecked_at`
  says when.
- **A one-machine address the script refuses.** `guard_mesh_task`
  accepted empty or loopback for every mesh address on one machine;
  vllm-, sglang- and ray-cluster refuse any address there (after the image
  pull), deepspeed-cluster refuses an empty one. The value must now be the
  kind the template declares as its default (`_one_machine_address`).
- **A guessed GPU count.** With no telemetry from the head and no catalog,
  `/serve` planned one GPU per node (TP 1 x PP N). It now refuses (409),
  naming why the count is unknown.
- **MCP `list_run_capsules`** takes `group_id`, as the route does.
- **Docs out of date:** the MCP tool table (the seven cluster tools, the
  capsule group filter, the handshake's tool count, now 60), a cluster
  recipe in `docs/manifold-skill.md` (what `get_skill` returns),
  `docs/custom-templates.md` (the secret_env allowlist with
  `RAY_AUTH_TOKEN`, and `network: mesh` with its `cluster` block),
  `.env.example` (`TAILSCALE_AUTHKEY` picks the cluster mesh default and
  goes to every node of a tailscale-mesh cluster, which joins with
  `--ssh`), the sshd-only sentences in README.md, docs/agent-on-gpu.md and
  CONTRIBUTING.md, and CLAUDE.md's layout list (the four new modules, the
  cluster templates, the playbook).
- **Dashboard copy.** A multi-node cluster read "N historical nodes", and
  the launch form said Manifold does not connect separate machines. It now
  reads "N nodes", and the form says it launches one machine while a
  cluster of several is launched through the API or MCP and is off until
  the owner raises `clusters.max_nodes`. Copy and a comment only; `npx tsc
  --noEmit` is clean.

### Found and not fixed

- **The host firewall admits more than the rule's text names** (nit). It
  accepts DHCP and DHCPv6 replies to the client ports and some ICMP and
  ICMPv6 types from the public network, as the stage 2a entry lists with
  its reasons. Owner decision 1 and the amended CLAUDE.md sentence name
  only TCP 22 and the mesh's UDP port. Dropping the DHCP accepts risks a
  node losing its address on renewal (the IPv4 one may be redundant; the
  DHCPv6 one is not), and that cannot be tested here. The owner decides:
  keep them and widen the rule's wording, or drop them after the live run.
- **No `TAILSCALE_AUTHKEY` means a WireGuard mesh** (nit). Owner decision
  2 says Tailscale is the default mesh; the code (stage 1) picks tailscale
  only when the key is set, as the brief's "(default when TAILSCALE_AUTHKEY
  is configured)" says, and WireGuard needs a UDP port opened by hand. The
  owner should confirm this, or ask for a refusal that names both options.
- **A wrapper killed by anything but TERM** still leaves its tail running
  (SIGKILL cannot be trapped), as does a TERM landing in the instant
  between the tail starting and its pid being recorded. Manifold's own
  stop sends TERM.
- Still open from round one: the listener audit is read, not judged;
  SGLang worker ranks bind a port Manifold does not record; a stop that
  cannot reach its node is one-shot.

### Not verified

- The trap on Linux with bash 5 and procps pkill, and against a real
  provider's sshd. It was run with macOS bash 3.2 and BSD pkill, through
  a pipe and through a local OpenSSH sshd. procps pkill also kills the
  stop's own shell (its `docker rm` names the container); nothing reads
  that shell's status.
- Everything the earlier Phase 118 entries list as not verified.

## 2026-12-11 - Phase 118: review round three

Four findings from the third Phase 118 review, each confirmed in the code
and reproduced on the unfixed tree before anything changed, and two of
the four nits (a third nit was the first finding again). Each fix has a
regression test that was checked to fail without it (the fix disabled,
the test run, the file restored byte for byte, same hash). Nothing here
has run on a real cloud; multi-node still ships off
(`clusters.max_nodes: 1`). The research corrections in the stage 2a and
2b entries still override the brief.

### A stop just after the container ended replaced its exit code (confirmed)

**Found.** Round two's TERM trap (`kill $TAILPID; exit 143`) never read
the job's exit file. The wrapper waits up to about 3 s after that file
appears (the rest of its `sleep 2` poll, then a `sleep 1`), and bash runs
a trap only once the current `sleep` returns, so a stop landing in that
window (a cancel, or a cluster group's stop because a sibling failed at
nearly the same moment) recorded 143 for a container that had already
exited 0 or 3 on its own. Reproduced with the real wrapper and the real
stop in bash: a cancel recorded 143 over an exit file saying 0, and over
one saying 3; a deepspeed rank 0 that crashed with 3 was recorded 143.
The code was gone from the task row, the `[manifold] exited N` log line,
the worklog and the run capsule, while the restart poller (`_readopt_one`),
which reads the file, would have recorded 3 for the same task. Not a
regression against main (there the stream never ended), but a value no
process produced.

**Decided.** The trap reads the exit file first: `[ -s "$exitf" ] && exit
"$(cat "$exitf")"; exit 143`. The code the runner wrote stands whenever
there is one, the same rule the restart poller follows; 143 (the
wrapper's own, 128 + SIGTERM) is left for a stop that got there before
the runner wrote anything. The file's path is put in a shell variable
first, so a quoted path never has to sit inside the trap's single quotes.
Status and error are unchanged: "cancelled by user" and "stopped: cluster
group ..." still come from the backend's own labels.

**What changes for a reader.** Round two said a stopped or cancelled
running job records 143. That still holds when the stop is what ended
the job, with one more possibility: on a real node the stop's `docker rm
-f` kills the container, and its runner may write docker's 137 before
the stop's `pkill` reaches the runner. The trap then exits 137, the
container's real code. Which of the two you get is a race on the box;
both are true. The mock keeps saying 143. A job that had already ended
keeps its own code.

**Tests.** `tests/test_cancel.py`: with a stand-in docker whose container
exits at once, a stop sent once the exit file exists ends the wrapper
with that code (0 and 3), and `cancel_task` landing there records it on
the row and in the `exited N` line. `tests/test_cluster_groups.py`: a
deepspeed rank 0 that exited 3, stopped by its group when rank 1 failed,
keeps 3. The two round-two tests of an ordinary stop now accept 137 or
143.

### The listener audit could not read `[v6]%dev:port` (confirmed)

**Found.** iproute2's ss brackets a numeric IPv6 address and then
appends a bound device after the bracket (`[fe80::1]%ens4:546`).
`_split_local` read a device only inside the brackets, a form ss never
prints, so such a line was "unparsed", the node's audit was `unknown`,
and readiness, which needs every audit read, never came: the mesh stayed
`configuring` and then `degraded` with every pair reachable and every
firewall right. tailscaled binds its peer API to each tailnet address
with SO_BINDTODEVICE on tailscale0 (the research's fetched source), so a
Tailscale node prints exactly that line for its IPv6 address; a node
whose systemd-networkd runs a DHCPv6 client prints one for `fe80::` on
the public NIC. The owner's gating live 2-node run would have failed on
this alone.

**Decided.** `_split_local` accepts the device after the brackets (and
still the inside form; both at once is refused). A Linux device name
holds no `:`, so the last `:` starts the port. `_exposure` now calls a
socket bound to a mesh interface `mesh` whatever its address: only
traffic that arrived over the mesh reaches it. It used to call the
tailnet IPv6 peer API `public` (the mesh address list holds only the
IPv4), which the mesh payload would then list among the node's
`exposed` listeners. A link-local address on the public NIC stays
`public`, which is what it is. The audit is still read, not judged.

**Tests.** A pure test of both formats and the classification, with
lines that must stay unreadable. The mesh-stage FakeNode now prints
tailscaled's two peer API listeners on every Tailscale node (as real
nodes do), so the Tailscale happy path fails without the fix; a new test
runs a WireGuard mesh with a DHCPv6 client line to ready.

### A cluster's idle verdict was acted on after the whole pass (confirmed)

**Found.** For a cluster node, `_check_idle` only records the verdict;
`_judge_clusters` acts on it after the loop, cluster by cluster. In
between, the pass awaits the inline rescue of every ordinary box later in
the loop and the whole `terminate_cluster` of every cluster judged before
(rsyncs of up to 600 s per node). A request to the head in that time, a
node dropping to RECONNECTING, or a batch job starting was not seen. The
cluster was torn down mid-request; worse, `terminate(force=False)` on a
node it could no longer reach gets "attempted: false, unsaved: []" from
the rescue and destroys the machine with nothing saved. A box on its own
never had this: it is judged and terminated at its turn. This was a
regression against main in the configuration that ships today: a
one-node workspace is a cluster member, so it now goes through the
deferred path.

**Decided.** `_idle_verdict_changed` reads three things again just before
the idle teardown, for every live node: still connected; not touched
since the pass began (`touch_activity` stamps the clock, and an idle
verdict needs every node quiet for a whole window before the pass
began); no batch job running on it now (one fresh read of the running
tasks). Any of them holds the cluster, and its nodes say why in their
`cluster_active` reason. The next pass judges the cluster afresh. The
ceiling branch already re-checks reachability at judge time
(`_cluster_ceiling_blockers`) and is unchanged.

**Tests** (`tests/test_clusters_multinode.py`): with a slow rescue of the
first cluster (or of a lone box behind a cluster), traffic to the other
cluster's head, its node dropping, or a batch job starting on it keeps
it up; the first goes down as before.

### A queued group whose cluster can never run it never settled (confirmed)

**Found.** Two halves.
- A group queued on a cluster that was then torn down, or that lost a
  node, was passed over by the pick in silence every tick: its members
  stayed `queued` for good, and an agent following `/serve`'s `next`
  text polled the head task forever. The idle sweep does not count
  queued work, so a group waiting on a degraded mesh is exactly what a
  reaped cluster leaves behind.
- While a teardown was requested but not finished (rescuing, or blocked
  on unsaved files), the cluster still read `active` with mesh `ready`,
  so the group was picked every 30 s. `recheck_mesh` hit
  `cluster_group_plan`'s "being torn down" refusal and returned it as a
  reason without probing or marking anything, and the gate wrote to
  every member's log, a task event and a `cluster_group_held` audit row
  that the mesh "was re-checked first and no longer holds, so it is
  marked degraded until the mesh stage proves it again". None of that
  happened, and the mesh stage never runs for a cluster under teardown.

**Decided.**
- `_settle_unstartable_groups` runs every tick, beside
  `_settle_launch_bound` and for the same reason (the pick returns early
  when nothing is connected, which is what a torn-down cluster leaves).
  A queued group (no member dispatching or being stopped) whose cluster,
  named by its capsule, is gone, terminated, failed, being torn down, or
  has a node whose machine is gone (`launch_gone`) is settled: every
  member "not started: its cluster <id> is being torn down" (or "is
  terminated", "lost rank N (the machine is gone) ..."), one
  `cluster_group_stopped` audit row, the head's settlement the one
  notification. A teardown is never withdrawn and a gone machine never
  comes back, so neither can be waited out. A degraded mesh with every
  node still there keeps waiting, as designed. "Cannot tell" (no capsule
  record, a read that fails) waits.
- `recheck_mesh` now raises `LaunchRejected` when the cluster cannot be
  re-checked at all, having probed and marked nothing. The gate words its
  note from what happened: "not started yet: cluster <id> is being torn
  down" for that, "the mesh could not be re-checked ..." for an error, and
  the "marked degraded" text only when the re-check probed the nodes and
  marked it.

**Tests** (`tests/test_cluster_groups.py`): a group on a cluster whose
teardown is blocked is settled with no held rows; one whose cluster was
torn down, and one whose cluster lost rank 1, are settled; one waiting
on a degraded mesh still waits; a teardown asked for during the gate
gives the true note, leaves `mesh_state` ready, and the group is settled
on the next tick.

### Nits

- **Fixed: the skill playbook** said untargeted work never lands on a
  cluster node. That holds only for multi-node clusters, and every
  cluster launchable today is one node. It now says so, and that MCP
  `run_job` takes no target.
- **Fixed: a self-contradictory one-machine refusal.** A custom mesh
  template whose address default is neither empty nor loopback (say
  `0.0.0.0`) was refused with "'mesh_ip' is '0.0.0.0' (one machine:
  '0.0.0.0')". It now reads "(one machine: empty; its default '0.0.0.0'
  is not a one-machine value)". Bundled templates read as before.
- **Same as the first finding:** the real-shell reviewer's nit about the
  trap and the exit file.

### Found and not fixed

- **The capacity guard can miss a create that answers during its own
  await** (nit, pre-existing on main for single launches).
  `_guard_capacity` lists the launching cloud, then awaits the other
  clouds' lists, then counts pending rows. A row whose create answers in
  that await is in neither count. Reading the pending rows earlier would
  reopen the interleaving the one-admission design closes (its last await
  must come before the count). The fix is to count as pending every
  admitted row whose instance id is not in the list just taken, which
  touches how rows on other clouds are counted, so it is left for its own
  change. A cluster makes the gap N rows wide.
- **The group stop blames whichever member's stream ended first.** A rank
  that crashed first but whose wrapper was still in its window is
  recorded "stopped: ... member <other> failed", with its own exit code
  now kept. A member that exited 0 on its own just before a sibling's
  failure is likewise recorded failed, "stopped: ...", exit code 0.
- **A stop's exit code is a race between 137 and 143**, as above; both
  are real.
- **The cluster ceiling reads batch pins once per pass**, like main's
  single-box ceiling.
- Still open from rounds one and two: the listener audit is read, not
  judged; SGLang worker ranks bind a port Manifold does not record; a
  stop that cannot reach its node is one-shot; the host firewall admits
  DHCP and some ICMP beyond the rule's text; no `TAILSCALE_AUTHKEY` means
  a WireGuard mesh.

### Not verified

- The ss format with a device after the bracket comes from iproute2's
  source (`inet_addr_print`, `sock_addr_print`), not a capture: this Mac
  has no ss. Whether the stable tailscaled the nodes install already
  binds its peer API by device was not checkable offline; the parse fix
  holds either way.
- The trap's 137-or-143 race on a real node with real docker, and the
  trap with Ubuntu's bash 5 and procps pkill. Run here with macOS bash
  3.2 and BSD pkill.
- Everything the earlier Phase 118 entries list as not verified.

## 2026-12-11 - Phase 118: review round four

Two findings from the fourth Phase 118 review, each confirmed in the code
and reproduced on the unfixed tree before anything changed, and four of
the six nits. Each code fix has a regression test that was checked to
fail without it (the fix disabled, the test run, the file restored byte
for byte, same hash). Nothing here has run on a real cloud; multi-node
still ships off (`clusters.max_nodes: 1`). The research corrections in
the stage 2a and 2b entries still override the brief.

### The idle re-read missed keep-alive and GPU work (confirmed)

**Found.** Round three's `_idle_verdict_changed` read three things again
before a cluster's idle teardown: the connection, the activity clock and
running batch jobs. Two holds of the per-node pass touch nothing, so the
clock could not see them change while the pass waited on other rescues:
`set_keep_alive` (it writes the flag and an audit row saying "idle
auto-termination off") and a telemetry sample (its own loop) showing GPU
work. Reproduced: two idle clusters; keep-alive switched on for the
second's head during the first's rescue, and the second was torn down
anyway; the same with a 95% sample. In the configuration that ships this
was a regression against main: with two one-node workspaces, main judged
the second at its own turn and spared it; the branch recorded both
verdicts first and tore the second down. Rescue-first still held
(`force=False`), so files in scope were saved; the machine the user had
protected was not. (The skeptics corrected the reviewer's other case, one
workspace ahead of a lone box: main destroyed that workspace at its own
turn too.)

**Decided.** `_idle_verdict_changed` also asks, for every live node,
`keep_alive_enabled` and `_telemetry_says_busy` over the same window the
per-node gate uses (the node's effective idle timeout). Either holds the
cluster, and its nodes say why in their `cluster_active` reason ("n0 was
switched to keep-alive after it was judged idle", "n1 shows GPU work:
..."). Every other per-node hold that can change while the pass waits
already stamps the clock (a request, a job, an endpoint registered, a
detached command started or seen alive). Two cannot appear on a node
judged idle: a launch never goes back to booting, and an auto-managed
job owns only the launch it made. The re-read stays a read; the next pass
judges afresh, and its per-node gate spares and touches a busy node as
before.

**Tests** (`tests/test_clusters_multinode.py`): keep-alive switched on
during another cluster's rescue; two one-node workspaces with keep-alive
switched on for the second; a 95% sample during another rescue; and a 2%
sample as the control, which still lets the cluster go down.

### A multi-node cluster from before Phase 118 was taken for a mesh cluster (confirmed)

**Found.** Until Phase 113b (`798e5ac`, 2026-12-10) `launch_cluster` made
one ordinary launch per node with nothing between them, and the
dashboard's form asked for two nodes by default; the published 0.2.16
build is from before 113b. After the upgrade such a cluster has
`node_count` 2, two node rows, and `mesh_mode` and `mesh_state` null (the
migration adds them as NULL). Three things went wrong:

- `Dispatcher._multi_node` counted rows only, so both nodes were kept off
  untargeted work: with only those machines up, a plain `POST /tasks`
  stayed queued for good (on main it ran at once). The serving planner
  skipped both and advised `POST /clusters/<id>/serve`, which refused
  saying the two-node cluster "has one node and no mesh".
- Its status read `provisioning` with "waiting for the node mesh
  (mesh_state pending)". No mesh would ever be built (`_mesh_applies`
  needs a mode), and "pending" stood in for a null. The stuck
  `provisioning` was main's too (nothing wrote `active` there); the false
  detail was new.
- The idle sweep judged two separate machines as one unit: node A kept
  alive held an idle node B billing, where main reaped B on its own.

Reproduced with the reviewer's script and with a database the pre-113b
backend wrote itself (a real launch through its own route, under mocks),
opened by this tree.

**Decided.** `nodes_are_separate_machines(cluster)` (orchestrator.py,
pure): more than one node and no mesh mode. Only a cluster from before
Phase 118 has that shape: every multi-node cluster launched since records
a mode (`launch_cluster` refuses one without), and a one-node cluster has
none because it needs none.

- `Dispatcher._cluster_members` leaves such a cluster out, so its nodes
  are what main made them: ordinary boxes to the pick, the serving planner
  and the idle sweep (each judged and reaped on its own, with its own
  ceiling, through `_terminate_for`). `live_cluster_members` now returns
  the cluster's `node_count` and `mesh_mode` for this.
- Its status, every node active: `active`, with the detail "launched
  before Phase 118 as N separate machines with no mesh between them: each
  node works on its own, and nothing runs across them". A node reaped
  alone reads `degraded` ("terminated outside a cluster teardown"), as for
  any cluster; with every node gone it is `terminated`.
- `cluster_group_plan` refuses it by what it is, and says to aim the job
  at one node or launch a new cluster.
- The waiting-for-mesh detail no longer puts "pending" where the stored
  value is null; it says none is recorded (no cluster with a mode reaches
  that line today).
- The skill playbook's step 6 says such nodes take untargeted work.

**Why not keep them as one unit.** The one-unit idle rule exists because
the gateway touches only the head of a group running across a mesh, and
untargeted work is kept off to leave a group its GPUs. Neither applies to
machines that cannot run a group at all.

**Tests** (`tests/test_clusters_multinode.py`): the status, detail and
refusal of a pre-118 two-node cluster; an untargeted task picked onto one
of its nodes, with a mesh cluster beside it still kept off; node A kept
alive does not hold an idle node B, which is terminated alone with
`force=False`.

### Nits fixed

- **A tailnet listener called "mesh" on a WireGuard cluster.**
  `mesh_stage.probe_node` now gives `audit_listeners` only this cluster's
  own mesh interface. On a WireGuard cluster in tailscale connection mode,
  tailscaled's peer API (bound to tailscale0) reads `public`: reachable
  off the box, by the tailnet, which is what the module means by public.
  Tailscale-mesh clusters are unchanged. The audit is still read, not
  judged. Test in `tests/test_mesh_stage.py`.
- **A refused cluster teardown named the cluster under `instance_id`.**
  `TerminationRefused` keeps its kind, and the 409 handler names the id
  `cluster_id` for a cluster. A retry with `terminate_instance` would have
  been a 404. The route test asserts it.
- **`sync_outputs` said every rescue lands in `ephemeral-backup/`.** Its
  MCP text now names the per-node folder for a cluster node, a one-node
  workspace included, and points at the reply's `synced_to`.
- **The dashboard read every unfinished teardown as unsaved files.** Only
  a node blocked on unsaved files now gets "Kept running: some files could
  not be saved", the billing sentence and the force button. Any other node
  left up (an unconfirmed create, an ownership refusal, an error) gets
  "Not finished: some nodes are not known to be down", its reason, "Run
  the teardown again" and Dismiss; force is not offered, because it only
  skips the rescue. "Node provisioning...", "provisioning..." and
  "Assigning IP..." show only while the cluster or node status says it is
  coming up ("none recorded" and "no IP" otherwise), and the cluster's
  `status_detail` is shown under its row. `npx tsc --noEmit` is clean and
  eslint reports nothing new; the dashboard has no tests.

### Found and not fixed

- **An idle teardown that took nothing down still marks the cluster as
  being torn down** (nit). When every node is blocked, the stamp written
  before any node is touched stays, nothing clears it, and
  `cluster_group_plan` refuses `/serve` and `/jobs` for good while the
  cluster reads `active`. Round three's rule (a teardown is never
  withdrawn) is what lets a queued group settle instead of waiting
  forever; withdrawing a request the backend made, when it destroyed
  nothing, is a behaviour choice for the owner. It touches multi-node
  clusters only: the stamp gates cluster groups, and a one-node workspace
  whose idle teardown was blocked still takes ordinary work. The retry
  keeps its backoff.
- **A node whose sidecar could not be asked reports `files_found: 0` and
  `unsaved: []`** (nit, pre-existing on main in `rescue()`, now shown per
  node by the cluster report and MCP `terminate_cluster`). Only `attempted:
  false` hints at it, and that is also false when the sidecar answered
  with no flagged files. The fix is for `rescue()` to say "not asked"
  (null) instead of 0 and an empty list, which changes a report every
  caller and the dashboard read; left for its own change.
- Still open from rounds one to three: the capacity guard can miss a
  create that answers during its own await; the group stop blames
  whichever member's stream ended first; a stop's exit code is 137 or 143;
  the cluster ceiling reads batch pins once per pass; the listener audit
  is read, not judged; SGLang worker ranks bind a port Manifold does not
  record; a stop that cannot reach its node is one-shot; the host firewall
  admits DHCP and some ICMP beyond the rule's text; no
  `TAILSCALE_AUTHKEY` means a WireGuard mesh.

### Not verified

- The pre-113b reproduction ran under mocks, on a database the old
  backend wrote; no real install was upgraded. The owner's local
  databases hold no cluster rows (counted, read-only, by the reviewer).
- The dashboard changes were type-checked and linted, not looked at in a
  browser.
- Everything the earlier Phase 118 entries list as not verified.

## 2026-12-11 - Phase 118: review round five

Two findings from the fifth Phase 118 review, each confirmed in the code
and reproduced on the unfixed tree before anything changed, and two of
the three nits. Each code fix has a regression test that was checked to
fail without it (the fix disabled, the test run, the file restored byte
for byte, same hash). Nothing here has run on a real cloud; multi-node
still ships off (`clusters.max_nodes: 1`).

### The node the idle re-check named was reported idle (confirmed)

**Found.** Rounds three and four made `_idle_verdict_changed` read every
node again just before a cluster's idle teardown, and it held the cluster
correctly. But it returned only a reason, and `_judge_clusters` then
noted every node it had judged idle as `cluster_active` with `busy:
false`, the node the re-check had just found working included.
Reproduced: a 95% GPU sample on n1 while another cluster was being
rescued gave n1 `busy: false` in GET /instances (MCP `list_instances`);
a node whose connection dropped got false where the per-node pass says
`unreachable` with null; a batch job that started got false where the
pass says `batch_running`, true. In the configuration that ships (every
workspace a one-node cluster) this was a reporting regression against
main, which judged the second box at its own turn and said `gpu_busy`,
true. The wrong value lasted until the next pass (at least
`idle.poll_seconds`); nothing was destroyed, and the reason text named
the work.

**Decided.** `_idle_verdict_changed` returns an `IdleHold` (the node's
instance id, its state, its busy, and the reason for the whole cluster)
instead of a string. The node it names is noted with its own state and
busy. The other nodes judged idle keep `cluster_active`, false (their
own work was idle), with the same reason. The checks now run in the
order the per-node pass asks them, so the named node gets the state
that pass would give it:

- a batch job running on it: `batch_running`, true. Checked first now: a
  real job start also touches the clock, and the touch used to win;
- not connected: `unreachable`, null;
- kept alive: `keep_alive`, false, as the per-node pass says;
- GPU work in its window: `gpu_busy`, true;
- touched since the pass began, or no activity record any more:
  `cluster_active`, null. A touch is a request, a job, a terminal or a
  file transfer. Whether work runs there now would need the endpoint
  probe the per-node pass makes, so the re-check says it cannot tell,
  not false and not true.

The re-check is still a read, and the next pass still judges afresh.

**Tests** (`tests/test_clusters_multinode.py`): one case per hold (GPU
work, a dropped connection, a batch job whose start touches the clock,
keep-alive, a touch), each checking the named node's state and busy and
that the head stays `cluster_active`, false, with the same reason; and
two one-node workspaces, where the second reads `gpu_busy`, true.

### A worker that never connected held the cluster ceiling (confirmed)

**Found.** `_cluster_ceiling_blockers` took a node as never connected
only while it was launching, or booting with no `connected_at`. A worker
whose launch FAILED before SSH ever answered (a boot timeout, or a box
that came up `unhealthy`) keeps its machine id and is not gone, because
its machine may still bill, so it stays a member of the cluster. With no
connection it was reported "n1 is not reachable, so its files cannot be
saved", and the head's `max_lifetime` was deferred on every pass. When
the provider never lists the box as active (an `unhealthy` box), the row
stays `failed` for good, and the healthy head billed past the user's
ceiling until a person tore the cluster down. The documented rule (the
foundations entry: "unless a node that was ever reachable is unreachable
now") and the function's own docstring said otherwise. Reproduced with
the reviewer's test. Not a regression against main, which refused
clusters of more than one node.

**Decided.** A `failed` launch with no `connected_at` counts as never
connected, like a `booting` one. The provisioning gate stamps
`connected_at` the first time SSH answers, before any failure that can
follow, so on those two statuses its absence means SSH never answered.
An `active` launch is still always taken as reached: adopted and
orphan-repaired rows never get the stamp. The teardown is still
`terminate_cluster(force=False)`: the never-connected node's rescue has
nothing to ask and finds nothing, and every reachable node is rescued
first, as before.

One narrow window, reasoned from the code and not reproduced: after a
launch fails, its connection's supervisor can still reach the box, and
that is not stamped (the gate stamps only booting rows). The provider
then lists the box as active, and the reconcile sweep's orphan repair
makes the row `active` on its next pass, after which it is taken as
reached. Between the two, a box that answered and then dropped again
would be taken as never connected.

**Tests** (`tests/test_clusters_multinode.py`): a worker failed with no
`connected_at` and no connection; the head's ceiling takes the cluster
down, both nodes with `force=False`, and no `ceiling_deferred` row is
written. Control: a worker that failed after it answered SSH
(`connected_at` set) and is unreachable now still defers the ceiling. A
mutation that took every failed node as never connected makes the
control fail.

### Nits

- **Fixed: the `cluster_nodes.status` schema comment** listed
  `provisioning|running|failed|terminated`. It now lists the node's own
  statuses (`booting|provisioning|active|failed|terminated`, from
  `node_status_from_launch`) and says a row from before Phase 118 whose
  launch row is missing keeps what it was written with. Only the comment
  changed.
- **Fixed: "Ignored for one node".** The comment on
  `ClusterLaunchRequest.mesh_mode`, and the one in `_cluster_mesh_mode`,
  now say that one node records no mesh for a valid mode and that an
  unknown mode is refused (400) at any node count. The behaviour is
  right (a typo in a networking setting is refused, not dropped), so the
  words changed, not the code. `test_unknown_mesh_mode_is_refused` now
  pins it for one node.
- **Not fixed: a torn-down cluster keeps its last mesh state.** Listed
  below.

### Found and not fixed

- **The mesh fields of a torn-down cluster are frozen** (nit). After a
  teardown, `mesh_state` (on the cluster and its nodes), `mesh_error` and
  the last check's `firewall_ok` stay what they were ('configuring',
  'ready') beside `status: terminated`. Nothing acts on them
  (`cluster_group_plan` and the group settle read the status first), and
  the payload carries the status and `checked_at`. What a torn-down
  cluster's mesh fields should say (null, a value of their own, or the
  last check kept as history) touches the mesh payload, the stored
  report and the dashboard, so it is left for its own change.
- **A cluster with a worker that never connected is never idle-reaped.**
  That is the documented idle rule (a node "without a connection holds
  all of them"), unchanged here. With this round's fix a ceiling, when
  one is set, now takes such a cluster down; without one, a person
  does. Whether idle should follow the ceiling rule is the owner's call.
- **`keep_alive` reports `busy: false` whatever the GPU is doing**
  (pre-existing on main): the per-node pass returns before it asks the
  telemetry. The re-check follows it, so the next pass does not
  contradict it.
- **`cluster_active` is missing from the vocabulary readers are given.**
  MCP `list_instances` lists the states without it (and without
  `gpu_busy`, `booting` and `detached_running`), and the dashboard's
  `FleetPanel` shows a state it does not know as "not yet judged", so a
  cluster node held by another reads "not yet judged" there. Wording and
  UI only.
- **A deferred cluster ceiling writes one audit row and sends no
  notification**, unlike a single box's `ceiling_unreachable`.
- Still open from rounds one to four: an idle teardown that took nothing
  down still marks the cluster as being torn down; a node whose sidecar
  could not be asked reports `files_found: 0` and `unsaved: []`; the
  capacity guard can miss a create that answers during its own await;
  the group stop blames whichever member's stream ended first; a stop's
  exit code is 137 or 143; the cluster ceiling reads batch pins once per
  pass; the listener audit is read, not judged; SGLang worker ranks bind
  a port Manifold does not record; a stop that cannot reach its node is
  one-shot; the host firewall admits DHCP and some ICMP beyond the rule's
  text; no `TAILSCALE_AUTHKEY` means a WireGuard mesh.

### Not verified

- Nothing ran on a real cloud; every test uses mocks. The window in the
  ceiling section was reasoned from the code, not reproduced.
- Everything the earlier Phase 118 entries list as not verified.

## 2026-12-11 - Phase 118: review round six

Four findings from the sixth Phase 118 review, each confirmed in the code
and reproduced on the unfixed tree with the reviewers' scratch tests
before anything changed, and both nits. Three findings were round-five
fixes that did not go far enough; the fourth is new. Each fix has a
regression test that was checked to fail without it (the fix disabled,
the test run, the file restored byte for byte, same hash). Nothing here
has run on a real cloud; multi-node still ships off
(`clusters.max_nodes: 1`).

### The re-check stopped at the first node it found changed (confirmed)

**Found.** Round five gave the node the idle re-check named its own state
and busy. But `_idle_verdict_changed` returned at the first node with any
hold, and every later node was still noted `cluster_active`, busy false,
with a reason naming only the first. In multi-node serving that is the
normal case: the gateway touches the head, so n0 is found first, and
tensor or pipeline parallel drives every node's GPU. Reproduced: both
nodes at 95% gave the head `gpu_busy`, true, and the worker
`cluster_active`, false; a worker that dropped beside a touched head read
false, not null; one that started a batch job read false, not true. The
wrong value lasted until the next pass. Not a regression against main,
which refused multi-node clusters.

**Decided.** The re-check reads every live node and returns a list: one
`IdleHold` per node that changed, with that node's first hold in the same
order as before (batch job, connection, keep-alive, GPU work, a touch).
Each held node is noted with its own state and busy; a node read again
and found still idle keeps `cluster_active`, false, which is now true of
it. The cluster's reason joins every hold's, so it names each node and
what changed. The per-node check moved into `_node_idle_hold` so the loop
reads plainly.

**Tests** (`tests/test_clusters_multinode.py`): with the head touched
during another cluster's rescue, the worker shows GPU work, drops, or
starts a batch job; the worker reads `gpu_busy` true, `unreachable` null
or `batch_running` true, the head `cluster_active` null, and both carry
one reason naming both nodes. Both nodes at 95% read `gpu_busy`, true.

### A drop the re-check found kept its idle clock (confirmed)

**Found.** The per-node pass drops the idle clock of a node it finds
unreachable ("don't count unreachable time as idle"), so after a
reconnect the node starts a fresh window. The re-check noted the same
state and kept the clock. So a node whose SSH dropped while the pass
waited on another box's rescue, and came back before the next pass, was
judged on a clock that counted the outage as idle time and reaped on
that pass. In the configuration that ships this was a regression against
main: two one-node workspaces, the second drops during the first's
rescue and reconnects; main judged the second at its own turn, dropped
its clock and gave it a full window, while the branch tore it down about
15 s after it came back. Files in scope were still rescued
(`force=False`); work started during the outage, which Manifold could
not see, was stopped.

**Decided.** When the re-check's hold on a node is `unreachable`,
`_judge_clusters` drops that node's clock, as the per-node pass does. The
re-check itself stays a read. The label and the clock reset now go
together, which is what round five's "the state that pass would give it"
meant.

**Tests** (`tests/test_clusters_multinode.py`): one-node and two-node
clusters; the last node drops during another cluster's rescue and
reconnects; the next pass keeps it up and it reads `idle_countdown` at 0
s of an 1800 s window.

### "Ever reached" did not survive the orphan repair (confirmed)

**Found.** Round five took a `failed` launch with no `connected_at` as
never connected, and every `active` launch as reached. But a launch whose
SSH never answered is failed by `_await_provisioning` only after the box
is listed `active` at its provider (that is how `_wait_until_active`
returned it), so the reconcile sweep's orphan repair makes the row
`active` on its next pass: the adopt tick, every 30 s, or any GET
/instances. From then on the worker counted as reached, its connection
was not CONNECTED, and the head's `max_lifetime` was deferred on every
pass, "n1 is not reachable, so its files cannot be saved". That is the
symptom round five fixed, back within one reconcile tick, for the very
case its docstring named. Reproduced through the real
`_fail_provisioning` and `instances_with_state`. Round five's test set
the row to failed by hand and never ran the reconcile.

**Decided.** `connected_at` decides, whatever the status: a node with no
stamp never answered SSH and holds nothing; a node with one was reached.
For that to be true of every row, a new `ManagedConnection.on_connect`
hook (the twin of `on_disconnect`) runs each time a session comes up,
and `Orchestrator._open_connection`, the one place connections are made,
registers `_stamp_first_connect`: if the instance's launch row has no
`connected_at`, it gets one now. Failed and orphan-repaired rows that
answer are stamped like booting ones. `_cluster_ceiling_blockers` reads
the launch row again at judge time instead of using the rows read when
the pass began, so a node that first answered while the pass waited is
counted as reached.

**Why this is safe for what reads `connected_at`.** The provisioning
gate's budget, the booting card's countdown and a cluster node's
`provisioning` status read it only for a `booting` row; the other reader
is this ceiling rule. `boot_seconds` and the max_active budget use `active_at`, which the
orphan repair still never invents. For a booting row the stamp now lands
at the connect itself rather than at the gate's first tick that sees it,
up to one gate tick earlier, so the provisioning budget starts at the
first SSH answer it was always described as starting from. A box that
answers once between two gate ticks and drops is now stamped, so it is
failed as "answered SSH and then stopped answering" after its budget,
not as "never accepted an SSH connection", which was false. A row from
before this change that is reached again is stamped on that reconnect.

**Changed test.** `test_an_adopted_box_has_no_row_and_is_never_gated`
(`tests/test_provisioning_gate.py`) connected first and then pointed the
row at another instance. The connect now stamps the row that names the
box, so the row is pointed away before the connection opens, which is
what an adopted box (no row at all) looks like. Its assertions are
unchanged.

**Tests** (`tests/test_clusters_multinode.py`): a worker failed by the
real `_fail_provisioning`, then orphan-repaired to `active` by the real
`instances_with_state`, with no `connected_at`: the head's ceiling takes
the cluster down, `force=False`, and no `ceiling_deferred` row is
written. A repaired worker whose real `ManagedConnection` (mock SSH)
reaches CONNECTED is stamped, and once closed it defers the ceiling. A
worker that first answers during another cluster's rescue and drops
again defers it too (the judge-time read).

### Removing one queued member let the rest of its group start (confirmed)

**Found.** DELETE /tasks/{id} (the Jobs page's Remove, shown for any task
not running) refused only running tasks and tasks with queued
dependents. `db.delete_task` settled and deleted the row without the
dispatcher's group cascade. The pick compared the group's rows with its
queued rows, both now one short, so the head was taken alone: host
networking, `nnodes=2`, waiting for a rank 1 that no longer existed and
holding its node's GPUs until the runtime's own rendezvous timeout. The
same while the group waited on its pre-start gate (its members are still
`queued` there): the removed member's dispatch returned quietly and its
sibling went on to `docker run`. Reproduced through the real route on
the mock stack. This broke stage 2b's "taken whole or not at all".

**Decided.**
- The route refuses a queued member of a cluster group with 409: it is
  rank N of group G, which runs only whole, and the way out is POST
  /tasks/{id}/cancel, which stops the whole group; settled members can be
  removed after that. The Jobs page already shows the route's text in
  its error banner. A settled member can still be removed: by then its
  group was taken whole, or has been settled or stopped, so no pick waits
  on its row. The check sits beside the route's two existing ones.
- Behind it, `_group_never_starts` compares the group's rows with the
  roster frozen in its capsule. A queued group with a member missing is
  settled like any group that can never start: every remaining member
  "not started: its group's rank N no longer exists (removed before the
  group started), and a group runs only whole", one
  `cluster_group_stopped` row, the head's settlement the one
  notification. The settle runs each tick just before the pick, in
  `_dispatch_once` (the pick's only caller), so the pick never sees such
  a group. It also covers a row removed by
  any other path, for example a finished member cleared from history
  across a restart that left a sibling queued.

**Tests** (`tests/test_cluster_groups.py`): on the mock app stack, DELETE
of either member while the group waits on its gate is refused and names
the cancel route; the group then starts whole; after a cancel both settle
and the worker can be removed. With a member's row deleted directly, the
next ticks settle the head with that reason, it never starts, and one
`cluster_group_stopped` row is written.

### Nits

- **Fixed: a worker's idle countdown ignored its cluster's clock.** GET
  /instances `idle` for a worker whose head serves requests said it had
  been idle past the timeout ("0m left" on the card and the fleet panel)
  while the sweep, which judges on the cluster-wide clock, kept it up.
  `idle_status` now counts a cluster node from its cluster's most recent
  activity, as the sweep does, using the membership the last idle pass
  read (kept in `_idle_cluster_of`, so the list costs no extra query).
  Test: the head touched, the worker reads 0 of 1800 s.
- **Fixed: two pieces of group bookkeeping were never cleared.** A
  pre-start hold that has run out is dropped each tick (one entry per
  held group used to stay for the life of the process, also for a group
  settled while held). A member both cancelled by its user and stopped
  by its group settles "cancelled by user", and the group's stop request
  for it is now dropped with it, so `_stop_reason` no longer reports a
  stop for a settled task. Neither changed anything visible. One test
  each.

### Found and not fixed

- **The Jobs page still shows Remove on a queued group member.** The
  click now gets the 409 text; hiding or relabelling the button is a UI
  change, and the dashboard has no tests.
- **A group with one member settled and another left queued by a restart
  never settles** (reasoned from the code, not reproduced). If a member
  settles on its own (a batch rank exiting 0) while a sibling is still in
  its pre-start checks, and the backend restarts before that sibling is
  marked running, the sibling stays queued: the pick wants every member
  queued, the settle wants the same, and `_stranded_group` wants one
  running. The window is a restart inside a sibling's pre-start checks,
  after a rank that should be waiting for it has already finished.
- **A worker's countdown uses the last idle pass's membership**, so the
  node of a cluster launched since then counts on its own clock until
  the next pass (at most `idle.poll_seconds`), and its `idle_countdown`
  activity text, like before, gives the cluster's quiet time without
  saying it is the cluster's.
- Still open from rounds one to five: a torn-down cluster keeps its last
  mesh fields; a cluster with a worker that never connected is never
  idle-reaped; `keep_alive` reports busy false whatever the GPU does;
  `cluster_active` is missing from the reader vocabulary (MCP
  `list_instances`, FleetPanel); a deferred cluster ceiling writes one
  audit row and sends no notification; an idle teardown that took
  nothing down still marks the cluster as being torn down; a node whose
  sidecar could not be asked reports `files_found: 0` and `unsaved: []`;
  the capacity guard can miss a create that answers during its own
  await; the group stop blames whichever member's stream ended first; a
  stop's exit code is 137 or 143; the cluster ceiling reads batch pins
  once per pass; the listener audit is read, not judged; SGLang worker
  ranks bind a port Manifold does not record; a stop that cannot reach
  its node is one-shot; the host firewall admits DHCP and some ICMP
  beyond the rule's text; no `TAILSCALE_AUTHKEY` means a WireGuard mesh.

### Not verified

- Nothing ran on a real cloud; every test uses mocks. The connect hook
  ran inside the real `ManagedConnection` supervisor against the mock
  SSH connection, not asyncssh against a real sshd. The orphan repair
  ran against `MockLambdaClient`.
- The 409 text in the Jobs page's error banner was not looked at in a
  browser.
- Everything the earlier Phase 118 entries list as not verified.

## 2026-12-11 - Phase 118: review round seven (report only, then fixed by hand)

Round seven was a report-only review (two reviewers, two skeptics per
finding, no repair agent): the round-six changes, and a final check of
everything that ships (`clusters.max_nodes: 1`) against main. One finding
was confirmed and three nits reported. The shipped-path reviewer found no
other regression: 940 of main's unchanged tests pass against this tree, and
the 7 failures among main's versions of the six changed test files are all
deliberate (each is named in an entry above). The fixes below were made by
hand, each with a test that fails without it.

- **Fixed: "SSH never answered" now needs evidence (the confirmed
  finding).** Round six read a missing `connected_at` as "SSH never
  answered", stamped by a connect hook. A machine bound to its launch row
  AFTER its connection was already up never got the stamp: the backend
  restarted while a node's create was in flight (Phase 117), startup adopted
  the machine before any reconcile, its SSH answered while it had no row,
  and the reconcile then bound it. Unreachable later, the ceiling took that
  node as never reached and destroyed it with nothing rescued, also for a
  shipped one-node workspace whose connection dropped while the pass waited
  on another workspace's rescue.
  - New launch column `ssh_unanswered_at`: positive evidence, written only
    where Manifold closes a launch knowing its SSH never answered (the box
    did not become active in time, it entered a boot-abort status such as
    'unhealthy', or its SSH never accepted a connection), and cleared the
    first time its SSH does answer.
  - The ceiling's rule is `dispatcher._ssh_never_answered`: still launching
    or retrying, booting with no `connected_at`, or carrying that evidence.
    Everything else, including every "cannot tell" (a row from before the
    column, a machine bound after its connect), is treated as reached, so
    the doubt falls on the side of the node's files. Round five's case (a
    worker that never booted holding a healthy head's ceiling for good)
    stays fixed, because a boot timeout writes the evidence and the orphan
    repair does not clear it.
  - Alternatives: keep stamping `connected_at` and also stamp at every
    place a row is bound to a machine (the bind sites are several, and the
    next one added would reopen the hole); or track "ever connected" in
    memory (lost on restart, which is exactly the path that failed).
- **Fixed: no invented `connected_at` (nit).** The round-six hook
  (`_stamp_first_connect`, now `_note_ssh_answered`) wrote `connected_at`
  on any row without one, so an active row from before Phase 110, or one
  the orphan repair flipped, got a restart's time in a column that means
  "the first moment SSH answered". It now writes `connected_at` only on a
  'booting' row (where it is that moment), and otherwise only clears
  `ssh_unanswered_at`. This affected single instances too.
- **Fixed: a backend teardown that destroyed nothing is withdrawn (nit,
  a regression in what ships).** Round four left this open as multi-node
  only. It is not: in the shipped config every workspace is a one-node
  cluster, and a blocked idle teardown left it reading "teardown requested
  by backend ... and not finished; run the teardown again" for good while
  its user worked on it, which invites an agent (or the playbook's "call it
  again") to finish a teardown nobody wants. On main a blocked idle
  termination left only its audit row and notification.
  `terminate_cluster(withdraw_if_all_blocked=True)`, passed only by the
  idle sweep's cluster teardown (idle and ceiling), takes the request back
  when every node was left running to protect its files and this call is
  the one that made the request (`db.withdraw_cluster_teardown` clears only
  that exact stamp). It writes a `terminate_cluster_withdrawn` audit row.
  The sweep still retries on its blocked backoff. A teardown that took any
  node down keeps its request (the cluster really is coming down), and a
  teardown a person or agent asked for is never withdrawn.
- **Fixed: the missing-member settle message (nit).** It said "removed
  before the group started", but a member that ran and finished can be
  cleared from history (Clear finished) while a sibling a restart left
  queued still waits. It now says only what is known: "its task row was
  removed".

- **Fixed: the cluster routes read status live (found by the live smoke
  test, not by a reviewer).** The sweep writes node and cluster status on
  the telemetry tick (30 s), so for up to a tick after a node's launch went
  active, GET /clusters said the node was 'booting'. Before Phase 118 a
  node's status was read off its launch row on every request. GET /clusters,
  GET /clusters/{id} and GET /clusters/{id}/mesh now call
  `sweep_cluster_now` (synchronous, DB-only) for a live cluster before they
  answer. Alternative: derive the node status inside `get_cluster_nodes`
  again; rejected because the sweep compares against what that returns and
  would then never write the column.

### Found and not fixed

- Everything still open from rounds one to six, except the two items
  fixed above (the never-withdrawn idle teardown stamp, and the invented
  `connected_at`).
- `_note_cluster_node_ip` runs at connect time, so on the same
  bound-after-connect path a node's public IP is recorded only at its next
  reconnect (seen by the round-seven reviewer, not traced).

### Not verified

- Nothing ran on a real cloud. The bound-after-connect path ran through the
  real `adopt_running_instances`, `resume_pending_launches` and
  `instances_with_state` against `MockLambdaClient` and the mock SSH
  connection. The withdrawal ran through the real `terminate_cluster` and
  `terminate` with the rescue stubbed to report an unsaved file.

## 2026-12-11 - Phase 119: the native agent harness

Manifold gets its own coding and general agent runtime
(`backend/app/harness/`): durable sessions driven by any model the `/v1`
gateway routes, working in a local folder, on a GPU instance or with no
workspace, behind Manifold's approval gates and audit log. Autopilot
(`agent.py`) and the chat tools (`chat_tools.py`) are unchanged.

Owner decisions (2026-12-11), binding on everything below:
1. Local shell: sandbox in Docker when it is usable; without Docker, every
   command that is not plainly read-only asks first. (Amended 2026-12-21,
   Phase 126: a person may allow one exact command for the rest of a
   session.)
2. Local workspaces need the admin role.
3. Local roots are an allowlist in config.yaml; empty means off; `/`, the
   home folder itself and the data dir are always refused.
4. External MCP tools ask unless the admin lists the tool under the
   server's `auto_approve`; a server's read-only hints are shown, never
   trusted.

NOT verified against a real model, real Docker, a real GPU instance or a
real MCP server process. Every test runs on a scripted model, a fake
Docker, a local stand-in for SSH and in-memory MCP servers. The real paths
are wired and read, not exercised.

### The prefix-cache rule: messages[0] and the tools never change

**Decided:** a session's system prompt and its `tools` list are rendered
once, at creation, and stored byte for byte (`system_prompt`, `tools_json`,
and a hash of both). Every request sends exactly those, then messages
rendered deterministically from stored turn rows. Everything that changes
per step (step count, git changes, token use, context percentage, spend)
goes only into a reminder attached to the NEWEST turn before it is first
sent, stored in that turn's `meta.reminder` and rendered identically ever
after. Adjacent user messages are merged after rendering (Gemma and Mistral
templates refuse two user turns in a row), which is also deterministic.
Pinned files (`AGENTS.md`, `CLAUDE.md`) and the project brief are read at
creation, so an edit reaches new sessions only, and so does a change to an
MCP server's tools.

**Alternatives:** rebuild the system prompt each step with live state
(Autopilot's approach); truncate old messages to fit, as Autopilot does
after 40 messages.

**Why:** vLLM's automatic prefix caching and SGLang's RadixAttention reuse
the KV cache only for a byte-identical prefix. One changed byte early in
the prompt makes the whole conversation recompute every step, which on a
local model is most of the latency of a long session. Truncation has the
same effect at every cut. The only sanctioned changes are compaction
(below), which starts a new epoch while messages[0] stays identical, and
the native-to-fallback switch, which happens only before the first reply
exists (so no cached prefix is lost).

### The reminder tag is `<harness_status>`

**Decided:** the per-step reminder is wrapped in `<harness_status>`, and the
system prompt says a message may end with one, written by Manifold, and that
it is information, not a request from the user. The design draft used
`<system-reminder>`; it was renamed during the build.

**Alternatives:** `<system-reminder>`.

**Why (as understood; the rename itself left no recorded reason):**
`<system-reminder>` is the tag agent hosts such as Claude Code use for their
own instructions. A harness that writes status under that name invites a
model to treat it as a host instruction, and makes text a tool returned
(a file, command output) that happens to contain the tag look like one too.
A tag named after the harness says what it is.

### Compaction instead of truncation

**Decided:** at `harness.compact_threshold` (0.78) of the effective window,
older turns are summarized by the session's own model into one
`<compaction_summary>` with five fixed sections (goal, decisions, work done,
plan, open problems) plus a "Files touched" list that is computed, not
written by the model. The newest turns are copied after it verbatim, never
splitting a tool call from its results, and bounded by tokens as well as by
count. One database transaction writes the summary, copies the tail and
bumps `prefix_epoch`. A summary that fails (an error, a reply cut at the
length limit, or no text once `<think>` is removed) is replaced by a
mechanical digest, and `summary_source` says which one was used. History
is append-only: nothing summarized is deleted.

**Why:** a summary keeps what the model learned; truncation forgets it and
breaks the prefix at every cut. The digest exists because a session must
never stop on its own summarizer.

### Checkpoints are shadow refs written with git plumbing only

**Decided:** before the first change of each step, the whole working tree
is committed into a temporary index under
`refs/manifold/checkpoints/<session>/<step>`, using only plumbing commands
(`read-tree`, `hash-object --no-filters`, `update-index`, `write-tree`,
`commit-tree`, `update-ref`). Rollback reads blobs with `cat-file --batch`
and writes bytes through the workspace jail itself, after saving the
current state as a `pre_rollback` checkpoint. Every harness git call carries
a fixed prefix (no hooks, no fsmonitor, no untracked cache, no external diff,
no gpg signing, `safe.bareRepository=explicit`) and `GIT_OPTIONAL_LOCKS=0`,
`GIT_CONFIG_NOSYSTEM=1`; filter drivers a repository defines are neutralized
for `git status` and `git diff`. `git_diff` uses `diff-index`/`diff-tree`.
Checkpoints are offered only when the workspace root IS the repository top
level; otherwise there are none, every write asks, and `git init` is never
run.

**Alternatives:** `git stash create` (touches the stash namespace and runs
porcelain); `git add` plus `git commit` on a branch (moves HEAD, pollutes
`git log`, runs hooks); `checkout-index` or `git restore` for rollback;
copying files aside.

**Why:** a repository's own config can run programs during ordinary git
commands: hooks, clean/smudge/process filters, textconv, external diff,
fsmonitor. A probe confirmed that porcelain `git diff` even rewrites the
real index. A harness that runs those on every step runs repository code
without approval. Plumbing with `--no-filters` stores and restores exact
bytes (so CRLF files and autocrlf repositories come back byte for byte) and
never touches HEAD, branches, the real index or the stash. A subfolder of a
repository is refused because a checkpoint of a subfolder cannot restore
what the agent changed outside it. Known costs: every checkpoint hashes the
whole tree; with `core.autocrlf` or LFS, `files_changed` can list files git
itself would call unchanged.

### Local workspaces: who, where, and how commands run

**Decided:**
- Local sessions need the admin role, an API token, and a non-mock backend,
  and are refused on Windows. Without a token the backend has no auth, so a
  web page could reach it (DNS rebinding) and drive commands on this
  machine; mock mode runs without a token by design.
- A root must be under `harness.local_roots` (empty = off) and is refused
  when it is `/`, the home folder itself or a folder containing it, or when
  it equals, contains or sits inside the data dir, the database's folder or
  the backend package (`backend/`). The checkout Manifold runs from can
  never be a workspace (it contains `backend/`); in development it is the
  data dir too, so nothing inside it can be one until `MANIFOLD_DATA_DIR`
  points elsewhere, after which a subfolder outside `backend/` can
  (corrected in round 25: the sentence used to say the repo itself could).
- `harness.local_sandbox: auto` uses Docker when `docker info` answers within
  5 s, else the host. In Docker a command runs in a fresh container that
  mounts only the root (its `.git` read-only on top), with no network, all
  capabilities dropped, no new privileges, pids and memory caps, the
  caller's uid, and a `timeout -k` inside the container so a backend crash
  cannot leave it running. On the host, every command that is not
  read-only asks first, whatever `gated_classes` says.
- Child processes get a scrubbed environment: an allowlist (`PATH`, `HOME`,
  `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_ALL`, `TMPDIR`) plus git safety
  variables. Each command runs in its own process group, killed on timeout
  or interrupt.
- Writes refuse any path with a `.git` component under case folding
  (`.GIT/config` landed in `.git/config` on APFS in a probe), any path
  inside the real git dir (catches a symlink to it), and a final component
  that is a symlink; local writes use `O_NOFOLLOW`. `read_file` refuses the
  git dir too, so it cannot read `.git/config` where `cat` would be refused.

**Alternatives:** operators may open local sessions; any folder; run on the
host with a denylist of dangerous commands.

**Why:** approving a host command is running it on this machine as the
user, so only an admin may. The backend refusals exist because a model
editing `backend/` under `--reload` would be running as the backend, and
one inside the data dir could read `.env` and the database. The backend's
own environment holds the `.env` secrets (load_dotenv), and a model-run
command must not see them.

### The shell risk classifier: read_only is an allowlist

**Decided:** `risk.classify` returns one of read_only, build_test, mutating,
network, destructive. A segment is read_only only if its command is in a
fixed table AND every option is in that command's allowed set; anything
unknown, unparseable, wrapped (`env`, `timeout`, `xargs`, ...), interpreted
(`python`, `sed`, `awk`, ...), redirected to a file, using `$(...)`, a
variable, brace expansion or a here-document is at least mutating. `git` is
never read_only in `run_shell` (the model has the hardened `git_status` and
`git_diff`). Removed from the design's table after probes: `diff` (follows a
symlink inside the workspace and prints the target), `rg -u`/`--hidden` and
bare `env`/`printenv`. On host and remote, the read_only verdict also needs
every path operand to resolve inside the workspace and outside the git dir,
with no `~`, `$` or glob characters; otherwise it becomes mutating ("reads
outside the workspace"). `grep -r` at the root counts as reading the git dir.

**Guaranteed:** nothing outside the table is read_only, and nothing outside
the build/test table is build_test. **Best effort:** telling network and
destructive apart from plain mutating (`x=rm; $x -rf /` is only mutating).
So un-gating `shell_mutating` while keeping `shell_destructive` is NOT a
security boundary; docs/agent-harness.md says so.

**Alternatives:** a denylist of dangerous commands; shlex with
punctuation_chars (it removes quotes, so `echo ';'` and `echo ;` look the
same).

**Why:** a denylist fails open on everything nobody thought of, and the
reviewers found 28 bypasses of the draft table (`rg --pre`, `find -fprint`,
`sort -o`, `cat <(id)`, ...). An allowlist fails closed: an unknown command
costs one approval, not a leak.

### Approval classes and their floors

**Decided:** five classes: `gpu_spend` (launch_gpu, run_job),
`shell_mutating`, `shell_destructive`, `external_mcp_write`, `file_write`.
config.yaml's `harness.gated_classes` holds the default (all but
file_write); a session may only add classes. Floors that no setting turns
off: a non-read-only command on the host, and an MCP tool not in its
server's `auto_approve`. `file_write` still asks when the write cannot be
undone (no checkpoints, or the path is ignored, inside a nested repository
or an untracked file over `checkpoint_max_file_bytes`). On a GPU instance
`build_test` asks like mutating while `shell_mutating` is gated; in Docker
it is free. `terminate_instance` has no class: termination always rescues
first, `force` is refused, and an unanswered card would keep a GPU billing.
Deciding a card needs admin when the session is local, or for an MCP call
to a server without `"operators": true`; non-admins do not see local
sessions' cards in `/approvals/pending`. Unanswered cards expire after
`approval_timeout_seconds` and count as denials. The model is told
"DENIED by <approver>" (the approver comes from the decide route's audit
row) or that nobody decided.

**Why:** owner decision 1 freed build/test only inside a container that
holds only the repository and has no network; a GPU box has neither
property. The MCP floor is owner decision 4: a server's own hints are
claims, not guarantees.

**The approval notification carries no preview.** The bell says "Agent
session needs approval: <class>" and names the session and the tool, never
the command, path or diff: notifications are readable by viewers, and a
local session's details are admin-only.

### Spend limit semantics

**Decided:** `spend_limit_usd` counts the dollars accrued by instances the
session launched through `manifold_ops.launch_gpu` (their purpose starts
with `harness:<session id>`), computed by `spend.launch_cost` exactly as the
Spend page does. The limit compares the UPPER bound; when any launch's rate
is unknown, the session refuses further launches with a sentence saying its
spend cannot be bounded. Model API token costs are not counted. GET shows
`spend_usd`, `spend_usd_upper` and what they count.

**Why:** reusing spend.py means the session and the Spend page can never
disagree. Comparing the upper bound is the conservative reading; an
unknown rate is "we cannot tell", which may not become "under the limit".
Manifold has no price data for model APIs, so counting them would be
inventing a number.

### The native-to-fallback switch

**Decided:** `tool_mode: auto` assumes native tool calling unless the
dispatcher's finished agent probe for that endpoint says the model makes no
tool calls. If the first request of a session (no reply exists yet) gets a
400 that says tools are unsupported, the session switches to fallback once:
the two fallback sections (the tool list and the `<tool_call>` protocol) are
APPENDED to the stored prompt, so the result equals a prompt built in
fallback mode, `prefix_epoch` is bumped and the switch is audited. After the
first reply the same error fails the session. `tools_json` keeps the frozen
schemas in fallback mode (they rebuild MCP tools after a restart); fallback
requests never send them. A malformed text call gets at most two repair
prompts in a row, then the reply is treated as final text.

**Why:** a server that refuses tools on the first call has cached nothing
yet, so rewriting messages[0] then costs nothing; later it would throw away
the cache and change what the earlier replies were answering.

### The event feed: durable rows, coalesced deltas, pruned after the turn

**Decided:** every session event is a `harness_events` row; readers (SSE,
long-poll, the MCP bridge) wake on a per-session asyncio.Event instead of
polling. Streamed text is buffered per (session, kind, call) and written as
one row once 512 characters are held or 50 ms pass (a timer writes held
text even if nothing else arrives); `publish` writes held deltas first, so
the order never changes. Once the turn row with the full text is saved,
that turn's delta rows are deleted; durable events are never deleted.

**Why:** a row per token would be thousands of writes per reply, and a
client that reconnects must still find everything. Pruning keeps the table
small. The `assistant_turn` event carries the full reply; the `tool_result`
event carries `summary` (the first 200 characters, DESIGN 3) plus
`spilled_to` and `diff`, and a tool's full result is its tool turn
(`GET /harness/sessions/{id}`).

### Restarts, interrupts and synthetic tool results

**Decided:** a graceful shutdown stops harness sessions FIRST (after the
`backend_stopped` row, before Autopilot, the dispatcher and
`orchestrator.shutdown`, which closes the SSH connections a remote kill
needs), bounded at 10 s for runs (a rollback in progress is waited for
until it ends; review round 3); each run writes `paused/interrupted_by_restart`
itself and its command is killed. At startup, after
`fail_orphaned_agent_runs`, `recover_after_restart` pauses what a crashed
backend left running, expires its approval cards (closing the gap Autopilot
still has), audits `harness_sessions_recovered`, and gives every tool call
without a result one that says exactly what is known:
- not started: "Not run: the session was interrupted (<cause>) before this
  tool started."
- started, then a restart: whether it finished is unknown; check the
  workspace first. A recorded local process group is killed only if its
  start time still matches (pid reuse); a recorded container is killed by
  name; a remote process cannot be reached at startup, so that is said.
- interrupted, stop confirmed: "it was stopped (process group killed). It
  may have partly run." Unconfirmed: "a stop was requested but whether it
  stopped is unknown."
- MCP: whether the request had been handed to the server is tracked; if it
  had, "it may still complete there".
Process details are written into a second `tool_started` event for the same
call (`process_started: true`), because the process starts after the first
one; clients de-duplicate by `call_id`. They are stored under the names
recovery reads (`lstart`, `container`). A run's status writes are
compare-and-sets on a `run_seq` bumped at every run start, so a stale run
can never overwrite a newer one.

**Alternatives:** fail the sessions, as Autopilot does; leave tool calls
without results (chat templates reject a call with no answer); say "failed"
for anything not confirmed.

**Why:** sessions are durable and a person should be able to resume them.
A model that reads "failed" for a command that actually ran will run it
again; "unknown, check first" is the only true sentence.

### External MCP servers: the trust model

**Decided:** servers are listed in `mcp_servers.json` next to the database
(gitignored; `mcp_servers.example.json` shows the format). The config is
strict: an unknown field, a bad name, both or neither of command and url,
non-local plain http, credentials in a URL, a relative cwd or a missing or
empty `${VAR}` makes that entry invalid with an error that names the
variable, never a value; other entries still load; a broken file never
stops the backend. `${VAR}` works only in `env` and `headers` and is
resolved at connect time. Values are never returned (GET shows key names),
logged or stored, and failure texts scrub configured values. A stdio
server gets only the env it lists plus the SDK's safe defaults. Tools are
namespaced `mcp__<server>__<tool>`, and a session's MCP tools are frozen at
creation. One owner task per connection opens and closes the SDK contexts.
Naming a server in a session, and deciding its cards, need admin unless its
config says `"operators": true`.

**Why:** owner decision 4, plus: a typo such as `autoApprove` silently
ignored would turn a gate the admin thought was off into one that is on,
or worse the reverse; a secret echoed in an error ends up in the audit log.

### Configuration never blocks boot

**Decided:** every `harness:` value that is wrong (a non-number, an
unknown sandbox mode, an unknown approval class) logs a warning and keeps
the default; lists fail closed (a `local_roots` that is not a list means
local sessions are off). config.yaml carries the whole block at its
defaults, documented, and a test pins that it matches the dataclass.

**Why:** other config sections stop the backend on a bad value, but a
backend that does not boot also stops the idle reaper that protects the GPU
bill. A harness setting is never worth that.

### Routes live in main.py

**Decided:** the ten `/harness/*` routes are thin closures in `main.py`,
with module-level request models, next to Autopilot's. Each takes the
caller's principal AND role and hands both to the runtime, which enforces
who may see and control a session; a `HarnessError` becomes an
HTTPException with the runtime's own status and sentence. The request
models forbid unknown fields. The SSE stream sends `id:` and `data:` lines,
a keep-alive comment every 15 s, honours `Last-Event-ID`, ends after
`max_seconds`, and refuses (404) before it starts streaming; it does not end
when the session settles, because a session at rest can start again. The
JSON long-poll waits only while the session is busy.

**Alternatives:** a routes module like `gateway_api.py`.

**Why:** `gateway_api.py` exists because its routes share a streaming
pipeline nothing else uses. These are ordinary JSON routes plus one SSE
route of the kind `main.py` already has, so CLAUDE.md's "the only routes
outside main.py" stays true. Forbidding unknown fields is new for this
app: a misspelled `gated_classes` silently dropped would start a session
with fewer gates than asked for.

### "harness" is a reserved principal

**Decided:** `"harness"` joins `RESERVED_PRINCIPALS`. Tool-level audit rows
(a command, a file edit, an MCP call, a rollback) use the actor `harness`,
with `by` (the session's creator) and `session` in the detail; the rows the
routes write use the caller. A LOCAL session's tool rows carry only
`{session, tool, ok}` plus ids and counts, never a command, path or
argument, because the audit log is readable by viewers.

**Why:** a person minted under that name would read, in the audit log, as
the agent itself.

### Smaller decisions a reader of the code will meet

- A null optional tool argument counts as "not given" (small models send
  `null`); a required null is still an error.
- An approved `edit_file`/`write_file` is refused if the file changed after
  the approval was asked for: the human approved that diff.
- `git_rollback` and `fork(rollback=true)` are refused while any session
  sharing the workspace is running; the rollback note goes to every
  non-cancelled session on that workspace. `fork(rollback=true)` restores
  the first checkpoint taken AFTER the fork step (a checkpoint at step s is
  taken before step s changes anything), and says so when there is none.
- `verify_workspace` counts are literal: a count the output did not print
  is null, never 0.
- Remote commands run under `setsid` with a pidfile, so an interrupt kills
  the whole process group on the box and confirms it with `kill -0`; a
  remote exit 124 counts as a timeout only when the elapsed time agrees.
- Remote writes go through one Python helper with `O_NOFOLLOW`, not sftp
  (which follows symlinks); the mount guard of a `/lambda/nfs/` root runs as
  its own command before every action and fails closed.
- Tool output over the spill threshold is saved once under
  `harness-scratch/<session>/` (gitignored) and the model gets the head,
  the tail and an exact `read_file` pointer; `read_file` itself is never
  spilled.
- The context window: the server's reported length, capped by the
  request's value when both exist; when only the config default is known
  and the server reports far fewer prompt tokens than were sent, truncation
  is suspected, the window is set to what the server saw, and the session
  compacts.

### Review round 1 (before the gate): what changed and why

Seven reviewers looked at the harness from different angles, and two
skeptics checked each finding (one tried to reproduce it, one tried to
refute it from the spec). Of 34 findings, 27 were confirmed (1 blocker,
13 major), 6 were contested and 1 was refuted. These are the decisions the
fixes made:

- **The shell classifier reads comments and here-documents exactly as
  bash does.** Before, text after `#` was read as commands, and a quote
  inside a comment swallowed the lines bash really runs: `ls #'⏎rm -rf x⏎#'`
  came out read_only and ran on the host unasked (the blocker). Reading
  more than bash reads is not fail-safe; only agreeing with bash is. bash
  3.2 (macOS `/bin/bash`) and bash 5 find the end of `$( )` differently;
  where the two readings differ, both are analysed, the worse one wins, and
  the command is at least mutating. This was checked against the real
  `/bin/bash` with a differential test list and about 37,500 fuzzed commands.
  The rejected alternative was refusing read_only for any `#` or `<<`.
  That asks for `ls # note`, and a here-document body could still lower
  destructive to mutating.
- **An option whose value is optional is read_only only in the attached
  form.** `grep --color` and `ls --color` must be `--color=never`; a bare
  `--color` never takes the next word as its value. Before,
  `grep -v --color never ~/.ssh/key` hid its file from the jail.
- **Each operand is jailed both physically and lexically.** It must stay
  inside the root and out of `.git` with symlinks followed (as a program
  opening it reads it) AND with `..` removed as text (as bash's `cd` moves).
  pnpm's `node_modules/foo -> .pnpm/...` links made `cd link/../../..` leave
  the root while the physical check passed.
- **rg is a recursive reader; `grep_search` never reads `.git`.** rg's
  hidden-file skip was probed and does not protect `.git`: `-g .git`,
  `-g '*'`, a `!.git/` line in `.ignore` and a cwd inside `.git` all print
  `.git/config`, which can hold a token. So a shell rg at the repository
  root asks on the host. `grep_search` always passes `--glob !.git` last,
  the remote fallback uses `--exclude-dir=.git`, and listing or searching
  inside a git dir (any letter case, through a symlink) is refused.
- **Local roots are compared by file identity, not by spelling.** On APFS
  `~/projects/DATA` is `~/projects/data`, so the data-dir and backend-dir
  refusals compare (device, inode) along each path's parents. Case-folding
  strings was rejected: it is wrong on case-sensitive volumes.
- **Owner decisions hold for the life of a session.** A session's local
  root (it must still pass the current `harness.local_roots`), its sandbox
  (a host session stops once `local_sandbox` is `docker`), and its MCP
  servers (still configured, enabled, and open to operators when an
  operator starts the run) are re-checked at send, resume and fork, at run
  start, and before every tool call that touches the workspace or an MCP
  server. A rollback re-checks only the local root and the sandbox: a
  revoked MCP server does not block it, because a rollback touches only the
  workspace. config.yaml is read at start, so a `local_roots` or
  `local_sandbox` change applies after a restart; `mcp_servers.json` edits
  apply at once. A failed check pauses the run with `access_revoked` and an
  audit row `harness_access_refused`. Failing the session was rejected,
  because an admin can restore access and resume. The operators rule uses the
  role of whoever starts the run, because a role is not stored per session.
- **`auto_approve` is read again before every MCP call.** Before, removing
  a tool took effect only at the next run.
- **Compaction always keeps what the model is about to answer.** The kept
  tail never starts after the turns the model has not answered yet: the user
  messages after its last reply (steering included), or, when that reply
  made tool calls, the reply and its results, or an interrupted or noted
  reply with its note. If those alone do not fit, the session pauses
  `context_exhausted` rather than paraphrasing them. (Round 2 adds: the
  user's current request is kept word for word on top of that, within the
  tail budget.) The summary allowance is `min(summary max_tokens, window / 8)`. The
  whole call cap zeroed the kept tail at every window under about 20K. The
  mechanical fallback digest now says where it cuts a user message.
- **Spilled copies are laid out for `read_file`.** Lines over 2,000
  characters are split in the saved copy and the pointer says so; output
  with no such line is still saved byte for byte. A `start_char` on
  `read_file` was the alternative.
- **An unknown outcome is `ok: null` and is always audited.** A tool that
  changes things and fails after its command started, or whose request was
  sent before the link died (`workspace.OutcomeUnknown`), reports ok null
  ("it may already have taken effect") and the registry writes the audit row
  the tool never reached. The same rule covers a spending manifold op that
  dies unexpectedly. (An MCP result that failed its output schema was a
  third case until review round 21; output schemas are no longer checked.)
- **Spending and destroying manifold ops are never cut in half.**
  `launch_gpu`, `terminate_instance`, `run_job` and `sync_outputs` run behind
  `asyncio.shield`; an interrupt leaves them to finish, their real outcome is
  audited, and shutdown waits up to 60 s for them before closing
  connections. Before, an interrupt mid-terminate could drop the connection
  and the host-key pin and leave a billing instance marked active. The
  consequence: an interrupt during a launch's admission no longer stops that
  launch.
- **A harness launch never uses fallback types.** The approval card names
  one type and price, so `launch_gpu` passes `allow_fallback_types=False`.
  Listing every fallback on the card was rejected, because the fallback set
  is chosen inside `request_launch` from live budget and policy. That would
  copy guard logic into the harness, and the set can change between the card
  and the launch.
- **Rollbacks hold their workspace.** A rollback, a fork with rollback and
  the `git_rollback` tool claim the workspace for their whole run. While the
  claim is held, a message's run waits, and a resume, another rollback or a
  fork with rollback is refused. A rollback that stops part way
  returns `incomplete` with the files changed so far; it never says "nothing
  was changed" after it wrote something, and both outcomes are audited.
  `fork(rollback=true)` is refused when this session's checkpoints were
  ever unavailable, instead of claiming no files changed. A fork whose
  rollback fails is returned and audited, not hidden behind a 409.
- **Every expired approval card is audited.** Restart recovery, a stale
  run and the cancel path expire cards one compare-and-set each, through
  one store helper, and write `harness_approval_expired` for each card they
  actually expired. A card a human decided a moment earlier keeps its
  decision.
- **A stop is never cut short by a cancel.** Each executor's stop sequence
  runs as its own task behind a shield: local SIGTERM, grace, SIGKILL;
  `docker kill`; or the remote TERM, grace, KILL. Before, a cancel between
  SIGTERM and SIGKILL left a command that ignores SIGTERM running.
- **Live tool output stops at 1,000,000 characters per call** with one
  marker. The tool's result and its spill are unaffected.
- **A search that did not finish is never "No matches".** It is an error,
  or the partial matches marked incomplete.
- **The long-poll reports `more`.** A client stops when the status is at
  rest AND `more` is false. Before, a full 500-event page reported a
  finished status with the final answer still unread.
- **Local sessions on the MCP audit trail.** The bridge's
  `harness_start_session` row for a local (or mistyped) kind holds only the
  kind, a refusal is recorded without its text, and the backend reduces any
  `harness_*` bridge row about a local session to its id.
- **The gate tests are mutation-checked** (`tests/test_harness_gate.py`).
  These tests cover serialized edits, the compaction's kept tail, reasoning
  and `<think>` text reaching the feed while the model is still streaming,
  live shell output, and an MCP server's readOnly hint never being trusted.
  Each test was run against a copy of the backend with the bug it names put
  back, and it failed there.

**Found and not fixed:**
- An open SSE stream can hold uvicorn's graceful shutdown for up to its
  `max_seconds` (default 3600), which delays `harness.stop()`.
- If the desktop app quits with `os._exit`, a host command keeps running
  until the next start, when restart recovery kills its process group.
- Nested independent repositories: their `.git` dirs were not known to the
  jail, so a shell `grep -r` or rg over them could read their config
  (closed in review round 5: recursive readers ask above any git directory).
- CDPATH on remote login shells, a here-document that starts inside a
  multi-line `$( )`, and `${...}` with quotes inside double quotes are not
  modelled by the classifier.
- `files_changed_by_session` on the host approval card is the difference
  from the session's first checkpoint, so it can include someone else's
  edits made meanwhile. It leaves out gitignored files and files too big to
  checkpoint, and a fork does not see its parent's checkpoints.
- The fallback digest is not bounded by the window. At about 11K tokens it
  can exceed half of a 16K window, and the session then pauses
  `context_exhausted`.
- `read_file` cuts any line of a WORKSPACE file at 2,000 characters (for
  example minified files) and says so; the rest of that line cannot be read
  with it.
- A call prepared early in a parallel group can have an approval class that
  is out of date when it runs (non-MCP tools only).
- Autopilot's `launch_gpu` still uses fallback types, and Autopilot's
  cancel can still cut `orchestrator.terminate` in half. Both predate this
  phase.

### Review round 2: what changed and why

A second round reviewed the round-1 fixes, with five lenses: differential
testing of the classifier against the real bash, the runtime and the tool
changes, a red team driving the real runtime as a hostile model, and doc
truthfulness. Of 22 findings, 20 were confirmed (2 blockers) and 2 were
contested. Both contested findings were treated as real.

- **A fail-safe syntax gate stands in front of read_only.** The first
  blocker: bash removes a backslash-newline before it reads `$`, so
  `echo "$\⏎(touch x)"` ran a substitution the classifier read as text.
  The classifier had produced a blocker in both rounds, so read_only and
  build_test now come only from a conservative subset of shell syntax. A
  command is at least mutating when it has a backslash-newline, a NUL, CR
  or other control character, text that is not valid Unicode, `$'...'` or
  `$"..."`, a background `&`, or more than 4096 characters. The raw-text
  checks do not depend on the scanner, and the gate only adds findings, so
  it can never lower a level. The scanner also reads continuations the way
  bash 3.2 does (probed at 60+ placements), because on a GPU box or in
  Docker the difference between mutating and destructive decides gating.
  The rejected alternative was fixing the scanner alone.
- **The classifier's work is bounded.** One 16 KB command used to freeze
  the backend for 11.6 s. Now the bash 3.2 reading runs once for the whole
  command, results are memoised, and the work budget is 64 characters
  scanned per character. Running out of budget gives `destructive` with a
  reason; mutating would let padding hide an `rm -rf` from a box that gates
  only destructive. Commands over 16,384 characters are refused by the tool
  schema (one shared constant). classify runs in a worker thread.
- **Manifold's own programs never load code from the workspace.** The
  second blocker: the remote file-ops helper ran `python3 -c` with the
  workspace as its cwd, so a model-written `json.py` ran on the GPU box. It
  now runs `python3 -I` (isolated: no cwd on `sys.path`, no `PYTHON*`
  variables) from `/`, as does the remote resolver. PATH on the box keeps
  only absolute entries, and the docker CLI starts from `/`. Refusing
  hostile module names was rejected (an endless list), and so was `-P`
  (Python 3.11+ only).
- **Nothing a command starts outlives it.** A lone `&` is mutating, and
  when a command ends, whatever it left in its process group is stopped,
  on the host and on the box (in Docker the container's end does it). The
  result says whether they were confirmed gone (`leftover_stopped`). A
  model that wants a long-running server uses a manifold op, not `&`.
- **Only the acting request can end with an unknown outcome.** Path
  lookups, the mount guard and read-only git calls turn a dropped link into
  plain "unavailable, never sent". Only the request that acts can be
  `OutcomeUnknown`. A failed write says whether it had touched the file.
- **Glob matching is per path segment, with fnmatch plus a bounded
  dynamic program over `**`.** The old translation to one backtracking regex
  could freeze the event loop on one pattern (14 `**/` segments took 8.6 s).
  A `**` that is not a whole segment is now `*`, and a pattern is at most
  1,000 characters.
- **`grep_search` searches exactly the files `glob_files` lists**, dotfiles
  included (`--hidden`), with `--glob !.git` last so it still wins.
- **`write_file` refuses lossy content over a file that is not UTF-8**, and
  "nothing changed" compares bytes. Writing back a lossy read would destroy
  bytes in lines the model never touched.
- **A run that waits for a rollback is visible.** The row keeps its
  status, `status_reason` becomes `waiting_for_rollback`, and send_message
  answers `deferred: true`. The long-poll treats that as busy, and an
  interrupt drops the waiting run (the message stays for resume). A new
  status was rejected because the brief fixes the status set.
- **One truth table for rollback outcomes, and a rollback is never cut in
  half.** `checkpoints.rollback_outcome` (done, partial, unknown, unchanged)
  drives the tool headline, the sharers' note and `performed`; `performed`
  false means no file was changed. `uncertain_files` lists every file a
  failed write or a cut batch may have changed. Route, fork and tool
  rollbacks run as their own shielded task, the same pattern as the round-1
  executor stops. An interrupt waits for the rollback and keeps its real
  result, the claim is released by the task itself, and `stop()` waits up
  to 60 s for rollbacks in flight (round 3 removed the limit).
- **Oversized tool-call arguments are replayed shortened.** Arguments over
  the spill threshold are stored in the turn as valid JSON with long
  strings cut to 2,000 characters and a note (200 characters if that is
  still over the bound; if even that is too big, or the text is not a JSON
  object, one `manifold_note` replaces the whole arguments). Round 3
  reworded the note: "the call was given the full value, and its result
  says what happened". The call runs with the
  original, which stays in `meta.original_arguments`. The cut is decided
  once, when the turn is stored, so the prefix-cache rule holds. Before,
  one huge argument made every resume pause `context_exhausted`.
- **Parallel read-only calls run at most 8 at a time.** This is a constant
  (DESIGN has no key for it) and sits below OpenSSH's default MaxSessions
  of 10. Results stay in call order.
- **Deeply nested JSON is invalid JSON.** A RecursionError becomes the
  call's argument error, never a failed run.
- **A cloud that did not answer is not a cloud that refused.** A
  `terminate_instance` that got no answer, an unconfirmed create, or a 5xx
  reports ok null ("may have taken effect; check list_instances"). A 4xx,
  a revoked key and Manifold's own guards stay ok false. Re-reading the
  instance after the error was rejected: that is another cloud call inside
  the shielded op, and it can fail the same way.
- **The user's current request survives compaction word for word.** Their
  messages since the model's last finished answer are copied ahead of the
  kept tail. The model reads them right after the summary, behind a note
  saying it is a repeat and not a new message. They count against the tail
  budget and give way, oldest first, only when they do not fit next to the
  pending turns. Pinning every tool step since the instruction was rejected
  (long runs would hit `context_exhausted`), and so was quoting the request
  inside the summary (a later compaction would summarize the quote).
- **Docs and the bridge follow the session's real states.** The bridge
  docstrings, the skill recipe and docs/agent-harness.md give the stop rule
  as: status at rest, AND `status_reason` not `waiting_for_rollback`, AND
  `more` false. They also say that `access_revoked` blocks resume, send
  and fork until an admin restores the access (an operator gets 403 for a
  server that is only closed to operators, and an admin may continue the
  session), and blocks a rollback only when the local root or sandbox was
  revoked (corrected in round 3).

**Found and not fixed (round 2):**
- With `rg` not installed, the local grep fallback runs the model's regex
  with Python `re`, and one catastrophic pattern can hold the GIL for
  seconds. A real fix needs the scan out of process (or `rg` bundled or
  required). That is an owner decision for the desktop build.
- No bash 5 was available to test against. The bash 5 reading follows the
  bash source. A difference there can at worst under-escalate destructive
  to mutating on a GPU box or in Docker, never to read_only.
- Bidi and zero-width Unicode are not gated. They do not change parsing,
  but they can make an approval card look different from what runs.
- `orchestrator.terminate` drops the connection and the host-key pin
  before the cloud call, so a refusal after that leaves a live box
  disconnected. This predates the phase.
- `sync_outputs` with a nonzero rsync exit reports ok false, although some
  files may have been copied.
- A current request larger than the tail budget is still summarized. The
  summarizer prompt and the fallback digest's 4,000-character head and tail
  are then its only protection.

### Review round 3: what changed and why

Round 3 confirmed 21 findings (0 blockers, 9 major) and 3 contested ones;
all 24 are fixed, each with a test that failed first.

**Classifier and locale**
- **The fail-safe gate has two locale rules.** A command is at least
  mutating when a non-ASCII character comes directly before `\`, `|` or a
  backquote, or a `$` directly before a non-ASCII character. A NAME=value
  word with non-ASCII characters in NAME counts as an assignment. Why: under
  GBK, Big5, SJIS and GB18030, bash 3.2 reads a UTF-8 character's last byte
  together with the next `\`, `|` or backquote, so `echo 丁\; touch X` ran
  touch. macOS bash 3.2 also reads single bytes as letters in UTF-8 locales,
  so `rg $ê'--pre=./x' a f` ran `./x` and was read_only. Relying only on the
  locale pin was rejected (the gate must hold on its own, and the pinned
  UTF-8 locales still read `$ê` as a variable); flagging every non-ASCII
  character before special characters was rejected (nearly every CJK
  command would ask). Cost: `grep -E '错误|警告'` now asks.
- **Commands run in a pinned locale, never the backend's.** LANG and LC_ALL
  are no longer passed through. The host uses the first of C.UTF-8 /
  en_US.UTF-8 that `locale -a` lists, else C. A GPU box and the container
  pick one with shell builtins, set again after the login profile on a line
  of their own. This departs from DESIGN 5.4, which kept the user's locale
  for output. Cost: bash's "line N" in error messages is one higher on the
  box and in Docker.
- **Late operands use both the GNU and the BSD reading.** For a tool not
  marked as permuting, every word from the first operand on is an operand,
  a late `--` or flag included: it counts toward `max_operands` (uniq, tr),
  the date and cd rules, and the jail. A lone `-` always goes to the jail.
  Why: BSD getopt stops at the first operand, so `cat f --` opened a `--`
  symlink into `.git/config` and `uniq f --` overwrote an outside file. A
  per-tool table of which tools read `-` as stdin was rejected: probing
  showed macOS `head`, `tail` and `wc` open `-` as a file.
- **cd rebasing is capped and charged.** At most 8 tracked directories and
  65,536 characters of rebased paths per command; past either the command
  is mutating and path tracking stops. Every join is charged to the work
  budget. `_strip_prefixes` is linear and operator matching cheaper. Why:
  20 chained `cd`s took about 40 minutes in a thread nothing could cancel.
- **Fix modes are edits, not build/test.** `--fix`, `--fix-only`,
  `--unsafe-fixes`, `--add-noqa` and jest/vitest snapshot updates make a
  build/test command mutating. Owner decision 1 frees checks, not source
  rewrites; DESIGN 9's `--check` rule for formatters already drew this
  line. `startswith("--fix")` was rejected because eslint's `--fix-dry-run`
  writes nothing. Best effort: a project's own script can rewrite files
  with no flag, and the checkpoint is what makes that undoable, in a git
  top-level root and only for files a checkpoint holds. In a folder that is
  not a git repository, or a subfolder of one, a Docker build or test runs
  unasked and nothing it changes can be undone (owner decision 1 keeps it
  free; review round 4, conf18).
- **env uses env's own assignment rule** (any word with `=` after its first
  character): `env a-b=1 rm -rf x` runs rm.

**Workspace and executors**
- **Every git dir under a Docker root is read-only.** A bounded walk before
  each run mounts nested `.git` dirs, in-root gitfile targets with their
  common dirs, and bare repositories read-only. A tree too big to check
  (300,000 folders or 20 s), a path that cannot be mounted, or an
  unreadable folder we own refuses the command; a git dir left writable
  never runs. Why: container code could plant hooks or `core.fsmonitor`
  that the user's own git then runs on the host. The system prompt's
  `sandbox_git` now comes from the same rule (`docker_sandbox_git`).
- **A partial write is an unknown outcome.** A write that failed after it
  began changing the file, or a remote file program that died, is
  `PartialChange`: ok null, audited, with its own follow-up sentence. An
  atomic temp-file-and-rename write was not done: it changes the inode,
  breaks hard links, may change ownership and extended attributes, and the
  same function restores checkpoints. That needs an owner decision.
- **The host clock runs on the command, not its output.** Python 3.11's
  `Process.wait()` waits for the pipes too, so a plain `cmd &` held them
  and was reported timed out after the full timeout. The command's own exit
  is now watched; then the group is stopped and the output drained for at
  most 2 s.
- **The remote end line is keyed by a nonce sent on stdin.** The wrapper
  reads 16 random bytes as its first stdin line and always writes
  `<nonce>:<status>:<rc>` last; only that exact line is cut. The old marker
  sat in argv and the pidfile name, so a command could read or forge it, or
  get its stderr cut at it.
- **Escaped processes are reported, not stopped.** `escaped: true` when a
  process outside the group still holds the output after the group is
  gone; run_shell and verify_workspace say so. The docs promise only
  process-group cleanup: macOS has no subreaper, and a Linux one on the box
  could not be verified here.
- **Coverage is judged against the step's own checkpoint, and again at
  execute time.** An existing file missing from the step checkpoint's tree
  (and not created by a `write_file` earlier in the step) is not covered,
  so its write asks. A write prepare judged covered is judged again just
  before it runs and refused if that no longer holds. Fingerprinting the
  ignore inputs was rejected: the checkpoint tree is the ground truth of
  what a rollback restores, and it catches every way the rules can change.
  Cost: extra git calls per covered write.
- **grep_search is given glob_files' list by name.** rg searches files
  named on its command line whatever the ignore files say; the glob is
  matched relative to `path`; a symlink is never followed. On a box it is
  one round trip (listing, a shipped `python3 -I` filter, then rg or
  `grep -E` through xargs). Why: "No matches" with ok true for a tracked
  file is a false answer.
- **The U+FFFD refusal applies to files over 4 MB too.**
- **A failure to start a remote command is classified.** asyncssh's
  `ChannelOpenError` (the box refused the channel or the exec request)
  means the command never ran: a plain failure. Any other failure while
  starting may come after the exec request was accepted, so an acting
  request is OutcomeUnknown (a lookup stays a plain failure). Why: round
  3's rollback rule reads a plain failure as "never sent".

**Runtime**
- **Rollback notes name who rolled back and whose checkpoint.** The tool
  path says "by the agent of session <id>"; every note says "checkpoint X
  (step N) of session S". "This session's agent" named the reader.
- **A rollback left to finish reports itself when it ends.** A hook on the
  rollback claim, run before the claim is released, puts the real result
  into the session's own inbox as a note; the left-to-finish text claims
  nothing that was not yet known. Rewriting the tool turn later was
  rejected (prefix cache, "never rewrite a stored turn").
- **Shutdown waits for rollbacks until they end.** The lifespan closes SSH
  and the database right after `stop()`, so any bound only moved the cut.
  Each rollback step has its own timeout; the wait is logged every 10 s. A
  user's cancel asked for before the shutdown stays a cancel.
- **Parallel groups settle each output when its call ends.** Spilled in a
  worker thread inside the call's slot; at most 8 full outputs are held,
  and results are written one per loop step in call order. N=32 outputs of
  8 MB went from a 1,949 ms write to at most 2 ms per write. A cap on calls
  per reply was rejected (bounds neither cost; not in DESIGN).
- **A rollback batch that never went out is not "may have changed".**
- **Manifold's inbox notes are not the user's request** in compaction and
  the digest (`meta.inbox_note`). `meta.synthetic` was rejected: it would
  reopen a finished answer.
- **Lone surrogates never fail a run.** Arguments keep the JSON escape;
  replies, deltas and (since round 4) the summarizer reply store U+FFFD;
  tool output and notes stored U+FFFD here and use display form since
  round 4 (see below); size checks use surrogatepass; user text holding one
  is refused with 422 (over HTTP since round 4: FastAPI's 422 is sent
  escaped when it cannot be written).
- **A message during an interrupt runs afterwards** (`after_interrupt`);
  during a cancel it is refused with 409. Before, it was reported as a
  steer that the stopping run never read.
- **Deep SSE chunks are skipped** like any chunk that is not JSON, in the
  harness and in the gateway (`feed_sse`, `error_in_event`, and since
  round 4 the raw pass-through's own parse in `gateway_api.raw_events` and
  the model client's non-stream and error-body readers), so /v1 streams are
  covered; a stream that itself raises RecursionError is a model error.
- **The cut-argument note claims only that the call was given the full
  value.**

**Docs and bridge**
- **A rollback is not blocked by a revoked MCP server** (the code already
  did this; the docs said otherwise). Dropping `mcp=False` was rejected: a
  rollback never calls an MCP server.
- **config.yaml's harness settings need a restart; `mcp_servers.json` does
  not.** The guide had promised a `local_roots` change applies at the next
  message. A test pins that the runtime never reloads its settings.
- A docs truth pass corrected about 30 smaller statements (audit coverage,
  the resume rule per paused reason, git in run_shell, gated classes fixed
  per session, the SSE and long-poll limits, and others).

**Found and not fixed (round 3):**
- EUC-JP, EUC-KR, GB2312 and CP949: after some characters macOS bash 3.2
  swallows any ASCII byte, blanks and quotes included. The classifier does
  not cover this; the locale pin does.
- `env -S "a-b=1 rm -rf x"` is mutating, not destructive (never read_only).
- `test_classify_is_fast_on_pathological_input` (0.5 s limit) failed once
  at load average 21.
- A `-` symlink in a repository makes `cat -` ask, although cat reads
  stdin there (over-classification).
- In Docker, container code can create a NEW `.git` in a writable folder,
  which the user's own git would then use there. Checking for new git dirs
  after each run is an owner decision.
- A process that leaves the group and lets go of the output is invisible
  and keeps running, on the host and on the box.
- A file swapped for a symlink between grep_search's check and rg opening
  it would be followed (needs a concurrent writer in the root).
- An end line split by `_LineSink`'s 64 KB flush is not seen live; the
  call then waits for the channel to close.
- `LocalExecutor._drop` closes asyncio's private `Process._transport`.
- An overwrite is still not atomic (see the partial-write bullet).
- A killed backend or desktop quit during a rollback leaves no durable
  record and tells no session; restart recovery does not adopt the orphan
  safety ref.
- About 450 ms of loop stall remains when 8 large outputs finish together.
- If the user interrupts, sends a message (deferred), then cancels before
  the run stops, the session ends cancelled with that message unread.

### Review round 4: what changed and why

Round 4 (51 agents, two skeptics per finding) confirmed 21 findings and 2
contested ones, refuted none. Each round-4 finding was a new instance of a
known kind, so each fixer swept the whole kind, not only the named line.
Four file-disjoint fixers wrote failing tests first; the coordinator then
applied what they asked of files they did not own.

**Classifier**
- **Numbers in shell text are ASCII (conf0, conf1).** A descriptor number,
  a `>&` target and every option-value number is 0-9 only; a quoted
  trailing `-` after `>&` is a file name, not a move. Rules that only raise
  a level keep their wider `\d`. `re.ASCII` everywhere was rejected (it
  narrows the escalation rules too), and so was `str.isdecimal()` (it
  accepts ٣). Why: `isdigit()` and `\d` accept ², ٣ and ２, bash does not,
  so `echo x >&٣` wrote a file unasked and `grep -v ²<f /outside` read
  /outside unasked.
- **Digits too large for an int before `<`/`>` are never read-only.** The
  word is kept as an argument and the command is at least mutating. bash 5
  passes it as an argument; bash 3.2 reads fd -1 and, with a close, drops
  it (probed: `printf BIG>&- -v PATH ./evil; cat f` ran `./evil/cat`).
- **Globs in echo, printf, true and false go to the jail (conf2).** A glob
  word with a `/` or a leading `~` is a path operand; one without a `/`
  reads only the working folder, which the jail already checks, so
  `echo *` stays free (a round-1 pin). Handing the jail only the glob's
  literal prefix was rejected: `echo */*` follows an in-repo symlink out.
- **`tail` refuses every `+` operand (conf3);** `tail -n +N` says the same.
  Only the follow modes DESIGN 9 names are refused; other ways a read-only
  command can run until the timeout are bounded by the timeout and the
  session stop.
- **Fix-mode spellings (cont0), best effort:** `--u`, short clusters with
  `u`, `--update.x`, ruff's inline `--config`, the pytest snapshot plugins
  and `go test -update`. Fixed although skeptic B argued it was not needed
  (config files can turn these on with no flag): it is cheap.
- **jq:** `ENV` is refused except as a field name, `modulemeta` is refused
  (it read `~/.jq`), and the rule is ASCII. `_URL_RE` no longer uses a
  Unicode `\b`; `classify` strips only ASCII blanks.

**Workspace, executors and checkpoints**
- **One rule for "git directory" (conf14, conf15, conf16).** `.git` in any
  letter case, or git's own shape (HEAD plus objects/ and refs/, or a
  commondir), written once (`GIT_DIR_RULES_SOURCE`) and shipped to the box.
  Nothing inside one is listed, searched, read, written, removed,
  checkpointed or rolled back. Name-only (the old rule) and a one-time walk
  (goes stale) were rejected. Cost: bare-repository test fixtures are
  invisible to the tools.
- **No write may complete a git dir (conf16).** Refused at prepare and in
  the file program. A card was rejected: it would invite approving exactly
  the plant (four uncarded writes made a repository whose fsmonitor the
  user's own `git status` ran).
- **Manifold's git is pinned (conf4).** Discovered once, passed as
  GIT_DIR, GIT_COMMON_DIR and GIT_WORK_TREE on every call, refused when
  `<work tree>/.git` leads elsewhere. The pin is stored with the session
  (`harness_sessions.git_pin_json`, copied by a fork) so a restarted
  backend keeps it. git_status and git_diff also refuse when checkpoints
  are off for the run; git_rollback relies on its own safety checkpoint,
  which goes through the same check.
- **Docker protects gitfiles and refuses a symlinked `.git` (conf5).** A
  bind mount follows a symlink and cannot pin it.
- **Stops cover the command's session (conf6).** GNU timeout and `set -m`
  jobs leave the process group but not the session; a group-only stop
  reported "stopped" while `timeout 3600 train.py` kept the GPU busy. The
  host lists the session through /proc or libproc; the box uses
  `pgrep -s`, else python3. A subreaper or cgroup was rejected (more
  machinery than the case needs). A confirmed interrupt also needs the
  output to end; a held output gives `escaped` and an unconfirmed stop.
- **"Changed" only after a step succeeded (conf7/17).** unlink, open and
  symlink change all or nothing, so a refused one changed nothing.
- **Searchers get `./<name>` (conf8);** rg and grep read a bare `-` as
  stdin even after `--`.
- **The Python grep fallback reads whole files (conf19).** A regex must
  never see half a line; a line over 16 MB or an unreadable file makes the
  result incomplete.

**Runtime**
- **Text UTF-8 cannot encode never reaches storage, a request or a response
  (conf9-conf12).** A model's own text stores U+FFFD (`storable_text`);
  everything else (git names, tool output and data, notes, MCP text,
  exception strings, approval previews, checkpoint and rollback file lists)
  uses `display_text`: a surrogateescape byte shows as `\xNN`, any other
  lone surrogate as its `\uXXXX` escape, so distinct names stay distinct.
  A call id that is not printable ASCII of 1 to 256 characters is
  synthesized. Safety nets: `EventHub.publish` and `wait`, `_view`,
  `build_messages`, `mcp_servers_view`. U+FFFD everywhere (round 3's choice
  for tool output) was rejected because it merges distinct file names;
  sanitizing in db.py was rejected because rows already stored and the
  read side stay uncovered.
- **Requests are sanitized when rendered.** For rows this build writes it
  is the identity; a row an older build stored with a lone surrogate could
  never have been sent, so no cached prefix changes.
- **A spill write that fails keeps the excerpt (conf13);** the call keeps
  its own result. A half-written scratch file is removed.
- **A failing parallel group stops and awaits its siblings; results are
  written in call order.** `asyncio.TaskGroup` was rejected (the status
  would read "ExceptionGroup"), as was waiting for every sibling (up to the
  1800 s tool timeout).
- **Limits the row cannot hold are refused (422)** by the routes and, for
  any other caller, by the runtime: a NaN or infinite `spend_limit_usd`
  (it made the session list unreadable for everyone) and a `token_budget`
  past 2^63-1.

**Bridge and HTTP**
- **Refusals that quote the request are always writable (cont1).** Two
  app-wide handlers send FastAPI's own 422 and HTTPException answers, and
  only when those cannot be rendered send the same JSON in ASCII (an
  `input` or `ctx` holding NaN or Infinity is dropped). A differential test
  pins that every answer that worked before is byte for byte unchanged.
  Dropping `input` from every 422 was rejected: it changes bodies clients
  read today.
- **Event cursors are clamped, not refused;** a `Last-Event-ID` that is not
  a plain ASCII number is ignored.
- **The MCP bridge refuses a NaN or infinite argument** before sending
  (JSON-RPC accepts `1e400`) and still writes the audit row, with the value
  as its repr.
- **conf18: the text changed, not the gating.** The guide and the system
  prompt now say when a Docker build or test can be undone. Gating them
  when there are no checkpoints is an owner decision.

**Found and not fixed (round 4):**
- Docker build/test in a folder with no checkpoints runs unasked and
  cannot be undone (owner decision 1 keeps it free; raising it is
  recommended).
- jq programs that never end or allocate without limit stay read-only; on
  the host nothing caps their memory (an rlimit in the executor, or taking
  jq off the list, is an owner decision).
- `which NAME` and `type -t`/`type -P` show whether an executable exists
  outside the root (names only; DESIGN 9 calls their operands names). A
  plain `type` is not read-only since round 16: it prints function bodies. `echo ~user`
  shows a home directory from the user database.
- Not run, from source only: the bash 5 oversized-number reading, jq 1.6's
  `$ ENV`, GNU tail's `+f` (none is on this Mac); the classifier is stricter
  for all three either way.
- Other snapshot or golden-file conventions (`cargo ... --bless`,
  project-defined flags, config files).
- New `.git` in Docker (round 3's owner decision) now also covers renaming
  a submodule's parent folder and recreating its gitfile; whether Linux
  allows that rename under a file mount was not verified.
- A box without procps `pgrep -s` and without python3 reports every stop as
  unconfirmed (truthful, noisy).
- Legacy rows only: `_result_positions` and `_incoherent_spans` match ids
  raw, so in a session the round-3 build wedged one call shows "no result
  recorded" in a fallback digest.
- A spill thread cannot be cancelled (since round 3).
- An HTTPException whose `detail` dict holds NaN would still answer 500; no
  route does this.
- `_git_listing` falls back to a plain walk past 128 MB of `ls-files`
  output (predates this round); Python `re` versus rg syntax and the
  round-2 ReDoS are unchanged.
- `/templates/{name}/render` answered 200 for a surrogate parameter (seen
  while probing, not a harness route, not investigated).

### Review round 5: what changed and why

Round 5 (63 agents) confirmed 23 findings and 4 contested ones, refuted 1.
No finding was a blocker for both skeptics; about seven were major. Most
were new instances of a class an earlier round had fixed once, so this
round's rule was: name the class, close it at one chokepoint, prove it
with a sweep or a property test, and prefer a stricter answer (ask,
refuse) over a cleverer parser. The fixers were cut off three times by
usage limits and a network failure; each continuation reviewed its
predecessor's partial edits before keeping them.

**Workspace, shell jail and executors**
- **One test for "in a git directory".** `PathFacts.inside_git_dir()`
  (the shared name-or-shape rule along the real path, plus the `.git`
  name on the path as asked) is the only test; every comparison against
  the session's pinned git dirs in a jail check was deleted, and
  `tools/shell.py` holds no rule of its own (`judge_operands`). Keeping
  the pinned-dir checks beside it was rejected: each round added a check
  with its own notion, and the next review found the caller still using
  the old one.
- **An operand with two readings asks.** A `..` directly after a
  symlinked folder is not judged (bash's cd reads by text, the kernel by
  links; the real mix matched neither check and read outside the root).
  `lexical_escape` is gone.
- **Recursive content readers ask above any git directory:** a bounded
  breadth-first walk (20,000 folders, 2 s; a bound hit counts as "holds
  one"), run inside the resolver round trip on a box. Recursive listers
  (`find .`, `ls -aR`, `tree -a`, `du -a`) stay read-only: making them
  ask would gut the read-only list in every git repository, and names
  inside `.git` are not contents. The guide says exactly that.
- **In Docker an operand with a glob or expansion character asks,** as on
  the host. A glob cannot be judged without expanding it, and the
  name-only guess missed git directories under other names. This adds
  friction in Docker (`cat src/*.py` asks while `shell_mutating` is
  gated), so it is listed for the owner below.
- **A root that is, or lies inside, a git directory is refused,** on both
  sides: everything in it is git's data.
- **The pin: one value per git call, one reader, checked at discovery.**
  A path may hold any character but NUL, so several answers in one output
  cannot be split (`splitlines()` also splits on U+2028 and friends).
  Gitfile and commondir are read exactly as git's setup.c reads them. A
  pin Manifold's own check cannot follow at the start means "git tools
  off, with that reason", never "something changed".
- **Nothing runs on a box without its nonce, and a stop that comes too
  early leaves a cancel file.** A cancelled exec request left the wrapper
  waiting until the link closed, and then it ran.
- **Restart recovery kills only on a start-time match** (DESIGN 20.11); a
  gone or unreadable leader gives `leader_gone` and nothing is signalled.
  Cost: a real leftover whose shell has exited is left running and said so.
- **A command that had already ended keeps its exit code** (`kill -0`
  before the TERM); its result's `ok` follows that code, and a GPU-box
  command known never to have started is `ok: false`, not unknown.
- **The listing separator is an empty record; names holding a line break
  are not given to rg or grep.** `--manifold-deleted--` and a newline are
  both legal in a path.

**Runtime**
- **One rule for values storage, strict JSON or UTF-8 cannot hold.**
  `ce.storable_value` (iterative, never raises) is applied where a display
  value comes in and again at every exit (events, the view, the session
  list, the gate, `build_messages`). NaN and infinities become the text
  `nan` / `inf`; nesting past 100 levels becomes a marker. Dropping the
  key was rejected for previews (a card would silently lose a field), null
  or 0 because they are stand-ins.
- **Arguments and schemas are kept exactly or refused.** Tool arguments
  holding NaN, an infinity, `1e999`, an integer over 308 digits or nesting
  past 64 levels are invalid arguments and the call does not run; an MCP
  tool with such a schema is skipped with a reason. Altering the value was
  rejected: it changes what the tool is asked to do.
- **Counts are 0 to 2^63-1 or not reported** (round 6: a prompt count must be 1 or more; 0 is "not reported") (`gateway_middleware._count`,
  `ce.reported_count`); an unusable count is estimated and flagged.
- **Listed file names use git's quoting** (`display_name`); other text
  cannot be made exact, so an approval card says in `preview_notes` when
  what it shows was changed for display. Escaping backslashes only in
  strings with a surrogate was rejected: it is not injective.
- **A call with no `tool_started` event did not run;** an MCP call that
  cannot be written is refused before dispatch, and before anyone is asked
  to approve it.

**HTTP (the whole app, not only /harness)**
- **What a request may carry is decided in four places, not per route.**
  Every body derives from `RequestModel` (no NaN or Infinity, integer
  fields fit 64 bits, no lone surrogate anywhere); a JSON body no model
  checks is read through `FiniteJSONRequest`; URL numbers use
  `FiniteFloat` / `DbInt`; every JSON answer is written by
  `SafeJSONResponse` (`app/safe_json.py`, shared with the /v1 gateway so a
  model server's NaN leaves out one value, not the whole answer). The
  guards refuse the same numbers themselves, because Autopilot, the
  harness tools and autowake call them without HTTP. Field-by-field
  bounds (round 4) were rejected: they missed five routes. Structural
  tests fail on a route, body model or URL number outside the rule, and a
  sweep of every route (8,307 requests) ends with no 500 and nothing
  stored on a refusal.
- **Free-form JSON keeps any integer;** only an integer field is bound to
  64 bits (a tool schema may say `"maximum": 18446744073709551615`).
- **Stored values an older build wrote are readable, never repaired
  silently.** A principal row with an infinite ceiling is listed without
  the field and its launches are refused with a sentence; a migration to
  NULL was rejected because NULL means "no ceiling".
- **An unusable spend limit refuses launches;** it is not "no limit".
  `validate_max_lifetime` / `validate_max_active` / the idle timeout refuse
  a non-finite number (a NaN ceiling was no ceiling), and
  `validate_max_active` now runs before the guards.
- **policy.yaml refuses a non-finite `max_hourly_rate_usd`,** and the .env
  writer refuses a value holding a line break or a NUL (four settings
  routes could write a second setting that way).

**Classifier (`risk.py`)**
- **Each tool says how it reads short options.** `_Spec.short_options` on
  every READ_ONLY row: `getopt`, `no_equals` (rg), `separate` (tree, jq: a
  valued letter only last in its cluster, value as the next word), `single`
  (nvidia-smi: one option per word, long values only attached). A
  tree-only special case was rejected (the next tool with its own parser
  would be missed), and so was refusing clusters everywhere (`ls -la`).
  Why: tree reads the letters after `-I` as more options, so
  `tree -Io x f` wrote f unasked. A test runs the real tools on commands
  generated from the table.
- **bash's printf is a language: no `%n`.** Any conversion ending in `n`
  is refused; the pattern reads more than bash does, never less. Taking
  printf off the list was rejected (too common), and so was an exact
  parser (bash versions differ on `%(..)T`). Why:
  `printf '%s%n' a PATH; cat f` ran `./1/cat`.
- **A final backslash is never read-only,** by a raw-text gate rule; the
  scanner also drops it. Scanner-only was rejected: the gate must not
  depend on the scanner.
- **`<&-` and `>&-` end at the dash.** The scanner splits there as bash's
  lexer does, and glued text is a problem. Judging only the raw target was
  rejected: the command would ask, but the scanner's words would still
  differ from bash's argv (`>&-rm -rf x` hid the `rm`). A generated parity
  test against real bash guards the class.
- **An unquoted `~` is allowed only in a path operand.** Refusing it only
  in jq's filter was rejected (printf's format is code too, and a table of
  "code words" is what the next review finds a gap in). Modelling bash's
  exact tilde rule was rejected (version-dependent). The jail already
  refuses every `~` in a path. Effect: `echo ~`, `echo ~root` and
  `which ~/x` now ask.
- **Build/test flags are looked for where the tool finds them.**
  `--inline-snapshot VALUE` as the next word; `--check` only as the first
  word (or first after cargo fmt's `--`); `--basetemp` and `addopts`
  anywhere in a word under every prefix; a glob that can expand to an
  option is not build_test. Tracking which options take values per tool
  was rejected: "first word" needs no table. Still best effort for config
  files.
- **`find . ')'` is refused:** macOS find reads it as a start path.
- **Stricter for ordinary commands, on purpose:** `tree -L2`, `echo ~`,
  `black . --check`, and in Docker `eslint *.js` / `mypy *.py` now ask.

**Found and not fixed (round 5):**
- **Memory by a number** (same class as round 4's jq item): macOS
  `tail -n 99999999999` on a pipe, `cut -c 99999999999`,
  `grep -C 999999999` and `printf '%500000000d'` allocate by the number
  (probed: 600 to 900 MB in 2 to 3 seconds). Only the shell timeout bounds
  them. Needs the owner's decision: a memory limit in the host executor, a
  cap on numbers, or both.
- **Recursive listers** (`find`, `ls -R`, `tree`, `du -a`) print the names
  inside git directories without asking. Kept: the guide says so; contents
  are never read.
- **In Docker,** a build or test in a folder without checkpoints runs
  unasked and cannot be undone; a glob operand now asks (`cat src/*.py`),
  which is friction the workspace fix added. Both are the owner's call.
- **Config-carried modes stay best effort:** a `pytest.ini` with
  `addopts = --basetemp=src`, `[tool.inline-snapshot] default-flags`,
  `cargo ... --bless`.
- `which ../x` / `type -P /path` still show whether an executable exists
  outside the root (names only).
- A GPU box whose login environment sets `POSIXLY_CORRECT` stops GNU grep
  permuting, so a late option word would be an unjailed file name (same
  family as `dotglob` / `CDPATH`, round 4).
- The output of a box command that had already ended when a stop arrived
  is not kept in the result; a stop that finds no pidfile is reported as
  unconfirmed and can leave one empty `<handle>.pid.cancel` file.
- A hard link to a git config placed elsewhere in the root, a `.git`
  gitfile's one line read by `grep -r`, and a symlink swapped between the
  check and the run are not covered.
- A git directory path that is not UTF-8 on a GPU box never matches its
  pin, so its git calls are refused (fails closed).
- `glob_segments` strips the pattern, so a glob cannot name a file with
  leading or trailing whitespace; legacy tool-call ids are matched raw; a
  spill thread cannot be cancelled.
- **HTTP:** config load accepts `.inf` / `.nan` for
  `max_hourly_spend_usd` (the guard then refuses every launch; refusing to
  boot is the owner's call). `1e400` in a gateway or alias body answers
  "not valid JSON" (a loose message). `POST /templates/{name}/render` with
  a lone surrogate answers 200, nothing stored. The WebSocket routes are
  outside the route sweep. A non-ASCII S3 key or GCP value is saved; real
  mode was not tested.
- **Not Phase 119, found on main:** `GET /instances/{id}/sidecar/diagnose`
  answers 500. `orchestrator.diagnose_sidecar` imports a function
  `app/diagnostics.py` no longer defines (lost in commit 8875467).
- **Decided from source or docs, not run here:** GNU coreutils / grep /
  find option parsing, tree 1.x, jq 1.5 and 1.6 clusters, rg before 14,
  nvidia-smi, bash 5.

### Review round 6: what changed and why

Round 6 confirmed 13 findings (2 major) and 2 contested ones; the classifier
lens found none. Four of them were regressions made by round-5 fixes.

**Workspace, shell jail and stops**
- **In Docker, an outside path that can lead back into the workspace
  asks.** `judge_operands` splits "outside" into `OPERAND_OUTSIDE` (the
  container's own file, free in Docker) and
  `OPERAND_OUTSIDE_MAY_LEAD_BACK`: text that stays in the root but leaves
  through a symlink, anything under `/proc` or `/dev`, and a recursive
  start that holds the root (`grep -r x ..`, `rg x /`). The root is
  mounted at its own path, so the host's verdict is wrong exactly for
  these. Making every outside path ask in Docker was rejected
  (`cat /etc/os-release` and `grep -r x /usr/lib/...` would ask); a
  `/proc`-only rule misses an in-root symlink to `/proc/self/cwd`. Host and
  GPU box are unchanged. The Docker branch now fails safe: only a plain
  `OPERAND_OUTSIDE` is free there, and an unknown verdict asks.
- **Every host interrupt goes through one stop that also watches the
  output.** `_stop_for_interrupt` is the only writer of `stop_confirmed`
  and `escaped`; `_note_ended_by_itself` keeps the exit code wherever
  nothing of ours had signalled the command yet. Two writers and
  per-phase handlers each left one moment where the text claimed what was
  not seen (an interrupt in the 2 s output settle claimed a detached
  process was stopped; a command that had exited 0 was "stopped, may have
  partly run"). Cost: an interrupt in the settle may wait up to 2 s more.
- **A GPU-box session that refuses to start leaves a mark.** The wrapper
  writes `<pidfile>.refused` before `exit 125`, and the end line then says
  `cancelled`. Inferring "never started" from exit code 125 was rejected:
  a command (or GNU timeout) can exit 125 itself.
- **The card reason keeps DESIGN 20.3's words and adds the cause:**
  "reads outside the workspace: .git/config (a git directory)", "(a glob
  or expansion: cannot tell what it reads)", "(`..` after a symlink: cannot
  tell what it reads)". `OPERAND_TWO_READINGS` is split from
  `OPERAND_UNCLEAR` so the cause can be named.
- **The root refusal advises by case:** a git directory itself, open a
  work tree; a folder inside one, use a work tree kept outside it.
- **Workspace messages name a file in display form** (`"a\nb" does not
  exist`), as the tools' own text does.

**Runtime and context**
- **Colliding display keys get one numbered suffix,**
  `<shown> (another key is shown the same: N)`, built from the shown key so
  every candidate is unique to one (key, N) pair: linear. Round 5's
  growing suffix was cubic in time (131 KB of arguments stalled the
  backend). Refusing such arguments was rejected: it covers only
  arguments, and `storable_value` must never raise.
- **A prompt count of 0 is "not reported".** Every request carries the
  system prompt, so 0 can only mean the server did not count; believing it
  turned off the token budget and compaction. A computed floor was
  rejected (not provable for every tokenizer); a completion count of 0 is
  still believed (an empty reply).
- **The compaction list is read back as real names:** `_listed_name`
  inverts `display_name` and accepts the result only if `display_name`
  reproduces the line, so the list is idempotent across compactions.
- **"More than 308 digits" is the integer rule,** checked on the text
  before Python converts it, so its own 4,300-digit limit never decides
  the reason. Integers from 1e308 to 1.8e308 are now refused too (stricter,
  harmless).

**File tools**
- **No pure-Python work that grows with file size on the event loop.**
  edit_file's plan, the closest-lines hint and every diff run in a worker
  thread; the hint has a 0.5 s budget and says when it gave up; at most 100
  replacement line numbers are reported; above 20,000 lines the diff is
  built in one linear pass (exact, not always minimal). A thread alone was
  rejected (a pathological difflib run holds a shared worker for minutes);
  a budget alone cannot stop difflib part way.
- **File names in file-tool text use `display_name`; `data` keeps the real
  name,** because `data` feeds checks that compare real names.
- **A write through a name in other letter case is refused with true
  advice** (round 7 corrected the advice: use the spelling the checkpoint
  holds, not the disk's), not mapped to the existing entry:
  finding the disk's spelling needs a listing the GPU-box adapter does not
  have, and `core.ignorecase` is wrong for a repository copied to a
  case-sensitive disk. The general refusal no longer promises a card: a
  retry is judged again and asks only if a rollback still could not undo
  it.

**Settings**
- **One rule for what a .env value may hold** (`config.env_line_problem`):
  no control character and no U+2028 / U+2029, a superset of what
  `str.splitlines()` and dotenv read as a line end. The writer and the
  settings routes both use it. Round 5's `str.isprintable()` refused real
  credentials paths holding a no-break space, a joiner or a new emoji,
  while the writer itself still let a form feed or U+2028 split a line.

**Found and not fixed (round 6):**
- A command that deliberately writes its own `<pidfile>.refused` and exits
  125 is reported, if interrupted, as never started (only a hostile
  command can; any marker is writable by the same user).
- A stop that finds no pidfile, and the buffered remote path, still say
  "unknown" or "stopped, may have partly run" for a command the cancel
  file kept from starting (truthful hedges).
- (Closed in round 7: the Docker lead-back rule was removed; an outside
  path asks in Docker too.)
- A server that reports `prompt_tokens: 1` on a config-default window makes
  the truncation rule store window 1, and the session pauses with
  `context_exhausted` (fails closed, visible).
- /v1 code, left alone: `LeakedToolCallFilter.feed` re-scans its held
  buffer per chunk (quadratic over a stream, no single long stall);
  `feed_sse` skips a stream chunk holding an integer over 4,300 digits.
- No size bound on a server's raw usage object or on one call's argument
  text (both linear now; a cap is an owner decision).
- A case-variant write wastes one step and one empty checkpoint before it
  is refused; Unicode normalization (NFC vs NFD) of names on macOS is not
  handled and would be refused like a case variant.
- Carried over: legacy tool-call ids are matched raw; a spill thread cannot
  be cancelled; an MCP call whose arguments hold a lone surrogate still
  asks for approval before it is refused.

### Review round 7: what changed and why

Round 7 confirmed 11 findings (3 major) and 1 contested one. Two of the
majors were new spellings past round 6's Docker "lead-back" rule, so that
rule was removed rather than patched.

**Workspace and shell jail**
- **In Docker an outside operand asks, as on the host.** The "outside but
  may lead back" verdict and its text rule are deleted; any operand this
  machine resolves outside the root asks in every sandbox. In Docker the
  card adds "(as this machine resolves it; the container may resolve it
  differently)". Patching the rule for each new spelling (`..` after a
  /proc magic link, `..` after an image symlink such as `/var/run`) was
  rejected: only the container knows where its path leads, and "asks" is
  the one answer that needs no list of spellings. Cost: reading the
  container's own files (`cat /etc/os-release`, `ls ..`) asks in Docker.
- **A /proc or /dev operand is "cannot tell" everywhere**
  (`OPERAND_PROC_OR_DEV`): those names belong to whichever process opens
  them, and Manifold's resolver is never that process.
- **The git-dir walk keeps "found", "gave up" and "cannot walk" apart:**
  `holds_git_dir` is True / False / None, and a box without python3 gives
  `WALK_UNAVAILABLE`. All three ask (gating unchanged); only "found" says
  "reads a git directory", the others say "may read ... (could not check
  every folder ...)" or "(cannot check on this instance)".
- **Every message that names a path from the model or from disk uses
  `display_name`** (workspace, shell, checkpoint and git-tool messages);
  `^...$` checks use `fullmatch`, so a trailing newline is refused.

**Runtime**
- **Argument reasons follow validity first.** The parse hooks record NaN,
  infinities and long integers and the reason is raised only after
  `json.loads` has read the whole text, so text that is not JSON is "not
  valid JSON" whatever it holds; valid JSON that is not one object is
  named as such; text too deep to read says its validity is not known.
- **A completion count of 0 is believed only for an empty reply** (no
  content, reasoning or tool calls); the summarizer's 0 is never believed.
  Round 6's premise is now checked instead of assumed.

**File tools**
- **An edit's output is capped like its input.** edit_file works out the
  result's UTF-8 size from the match count before building anything and
  refuses over 4 MB (EDIT_MAX_BYTES), so it never writes a file it could
  not edit again. Building first and checking after was the bug: one
  `str.replace` holds the GIL however it is threaded.
- **A card shows every change it asks a human to approve.** Above 20,000
  lines, edit_file's diff is one small change per replacement site, built
  from where each matched; the card carries `replacements`. write_file
  keeps the single first-to-last change and says so in a `note` before
  the diff whenever a smaller diff could exist; a cut card or result says
  how many changed lines were cut off. Patience-style anchoring was
  rejected as a new algorithm the next review would have to verify.
- **A case-only spelling refusal names what works:** the spelling the step
  checkpoint holds (when git says the disk ignores case), otherwise the
  name exactly as `glob_files` lists it. Size caps in the same class: a
  result's diff is capped at 64 KB, and a host shell card lists at most
  200 changed files plus a count.

**Settings**
- **A .env value must read back exactly.** `config.env_value_problem`
  reads `KEY=value` back with dotenv's own parser (interpolation on, as at
  start) and refuses the value unless it comes back identical; the writer
  and the settings routes both use it. Round 6's one-line rule let
  `GCP #2/creds.json` be saved and read back as `GCP`, and `${...}`
  expanded. A list of dotenv's special cases was rejected (the next one
  would be missed); writing every value in dotenv's quoted form was
  rejected as the larger change (every saved value changes form, and every
  reader of the file must agree on the escaping); the read-back check
  needs nothing elsewhere.

**Found and not fixed (round 7):**
- An MCP integer of more than 4,300 digits is dropped by the MCP library's
  own JSON reader before Manifold sees it: the server shows as not
  connecting, or the call as a timeout with an unknown outcome (the guide
  says so).
- An in-workspace symlink whose target goes through `/proc/self/cwd` is
  resolved in the resolver's own process. (Recorded as "Linux host only";
  that scope was wrong. On a GPU box the resolver runs in `/`, and a target
  that spells the root's own path after `/proc/self/cwd` resolved to an
  ordinary in-root file; the default root is the fixed
  `/workspace/ephemeral`. Fixed in round 26: a path that follows a symlink
  and passes through `/proc` or `/dev` is unresolved everywhere.)
- stderr text in error messages (rg/grep/listing failures) is program
  output and is not escaped.
- A small but nonzero completion count for a large reply is still
  believed (no floor can be proven).
- Diffing a pathological 4 MB file of about 2M lines peaks near 0.9 GB of
  memory (bounded by the 4 MB caps; the event loop never stalls over
  0.12 s). A line-count cap would remove it but leave the card with no
  diff; that is the owner's call.
- `core.ignorecase` is git's judgement from when the repository was made;
  a repository moved to another kind of disk can make the case advice
  wrong (nothing is written without asking).

### Review round 8: what changed and why

Round 8 confirmed 10 findings, every one rated minor by both skeptics; the
file-tool lens found nothing new.

**Workspace and shell**
- **After the login profile, put back what the jail judged against.** On a
  GPU box and in Docker the model's command runs in `bash -lc`, so the
  profile runs first and could `cd "$HOME"` or add an empty PATH entry
  (`export PATH="$X:$PATH"` with X unset), which made a free read run a
  workspace program or read outside the root. A line before the script now
  keeps only the absolute entries of PATH and LD_LIBRARY_PATH and runs
  `builtin cd -- <judged folder>`, refusing with exit 125 and a stderr line
  if it cannot. Dropping the login shell was rejected (it loses the box's
  conda and CUDA PATH); re-judging after the profile is impossible (the
  jail cannot see the profile). `builtin` keeps a profile's own `cd`
  function from running in the workspace.
- **One walk budget per command.** Every recursive operand of one command
  shares 20,000 folders and 2 seconds, each distinct folder is walked once,
  and operands reached after the budget ran out ask with "could not check
  every folder". A per-operand budget multiplied the documented bound (160
  spellings of one folder took 73 s on the host). A timed-out box resolver
  names the timeout.
- **Checkpoint names are displayed once**, where they are stored
  (`runtime._listed_names`); round 7 quoted them a second time.

**Runtime**
- **Fallback blocks are parsed exactly as written,** and what may follow a
  call is judged with the gateway's own whitespace (`ce.JSON_WHITESPACE`,
  pinned equal to the gateway's by a test). `str.strip()` treated a
  no-break space or form feed as whitespace and made non-JSON text look
  like JSON.

**File tools**
- **A large write_file diff shows its old and new lines in pairs,** so a cut
  card still shows the new text from the start of the change (round 7 put
  all removed lines first, and a large card showed no added line).
  Positional matching per pair was rejected as a new rule to verify.
- **A cut counts removed and added lines apart:** "K of the diff's M
  changed lines are cut off (R removed, A added)".

**Settings**
- **Key routes:** the Lambda key is stripped like the Shadeform key; both
  key routes apply the .env read-back rule before validating (a 422, not a
  500 after the call); and neither returns the validation error's own text
  (an HTTP library's error can quote the Authorization header, which holds
  the key), only its class name.
- **A GCP credentials path is saved as the absolute path that was
  checked** (`~` expanded, resolved): the SDK expands neither.
- **.env is read and written as UTF-8 by name** (on Windows the locale is
  cp1252 and every reader expects UTF-8) **and replaced in one step**
  (temporary file, fsync, `os.replace`, old permissions kept), so a failed
  write never empties it.

**Docs:** the MCP schema depth rule has an upper bound too (about 195
levels; deeper, the MCP library drops the message, like an integer of more
than 4,300 digits).

**Found and not fixed (round 8):**
- An absolute PATH entry inside the workspace (a profile that activates a
  venv kept in the root) lets a model-written program with a tool's name
  run in its place. Dropping in-root PATH entries breaks the user's venv
  tools; resolving every program in the classifier is new machinery. Owner
  decision.
- Profile-set loader variables other than LD_LIBRARY_PATH (LD_PRELOAD) and
  profile functions named like tools are the profile owner's own choices
  and are left alone; only `cd` uses `builtin`.
- At 20,000 lines or fewer a change whose removed lines exceed the card's
  8 KB still shows no added line (the diff stays difflib's); the cut names
  the hidden added lines. The same holds inside one huge edit_file
  replacement above the threshold.
- The worst-case write_file diff (4 MB, every line changed) peaks near
  540 MB of memory in a worker thread, bounded by the 4 MB caps.
- The gateway's leaked-call filter keeps only the first 256 characters of
  a line, so a line starting with 256 or more spaces and then prose can
  have an inline call recovered (gateway code, /v1 behaviour; the harness
  gives no wrong reason).

### Review round 9: what changed and why

Round 9 confirmed 7 findings and 2 contested ones, all minor; the walk
lens found nothing. Most were small gaps in round-8 fixes.

**Workspace and shell**
- **LD_LIBRARY_PATH is cut on both loader separators.** glibc's ld.so
  splits it on `:` and `;`, and an empty piece means the current folder
  (the workspace root after the `cd`). The sanitizer now splits with
  `IFS=':;'`, keeps the absolute pieces and joins them with `:`; PATH is
  still split on `:` only, as bash and execvp read it. Dropping any entry
  holding `;` was rejected: it throws away a real CUDA folder.
- **The walk-budget card names the command's budget:** "this command's
  check stops after 20,000 folders or 2 seconds in all". Since round 8 the
  budget belongs to the command, so a per-folder "more than 20,000" was
  false for a small folder named after a big one. A "not reached" marker
  through three resolvers was rejected as new machinery.

**Runtime (fallback tool calls)**
- **The repair reason reads blocks where the gateway reads them:** from
  `<tool_call>` to the next `</tool_call>`, whatever the fences say. A
  fenced block left open that runs past its code block over a real call is
  named as such; other fenced blocks are examples. The boundaries were
  checked against the real filter (0 mismatches in 200,000 streams).
  Changing the gateway's filter was rejected (it is /v1 behaviour).
- **Never silence when a tag is outside a fence.**
  `unrecovered_call_reason` is the runtime's one entry point; it returns
  None only when no `<tool_call>` stands outside a fenced block, and
  otherwise falls back to "no call could be taken from the reply; write
  each call ...". Round 9 showed the specific walk does not always find a
  cause.
- **finish_reason "length" is explained, not assumed:** "cut off" only for
  a block that never closes or when every block was good and the
  middleware dropped them; a fenced example needs no repair and a wrong
  block keeps its own reason.
- **Two calls on one line are accepted,** as the gateway accepts them (a
  block's line is measured from the end of the block before it), so a
  repair is not spent telling the model to move an accepted block.

**File tools**
- **A paired diff puts a line without its newline last,** old then new, as
  git and difflib do, so BSD `patch` (macOS) applies it as well as
  `git apply`; every other line pairs as in round 8. Going back to all
  removed lines first was rejected (a cut card would show no new text).

**Settings (the round-8 .env writer)**
- **The temporary file has the final permissions from its first byte**
  (the old file's mode, 0600 for a new file, via `os.open(..., mode)` and
  `fchmod`): created with the umask's 0644 and narrowed afterwards, it
  was readable by other users for a moment.
- **A symlinked .env keeps its link:** the file it points to is replaced.
- **A folder Manifold cannot create files in** (a read-only folder holding
  a writable .env) falls back to writing in place, as before round 8,
  instead of a 500.
- **A GCP credentials path keeps its symlinks** (absolute, `~` expanded,
  not resolved): a key rotated by repointing its link keeps working, and a
  symlink loop is "not found" (a 422) instead of `resolve()` raising.

**Found and not fixed (round 9):**
- When a GPU box account's login shell is zsh, the outer wrapper's PATH and
  LD_LIBRARY_PATH lines (`remote_env_exports`, the stop prelude) do
  nothing: zsh does not word-split an unquoted `$PATH`. The model's command
  is not affected (it always runs in `bash -lc`); Manifold's own git
  plumbing inherits the outer values. Lambda, GCP and Shadeform Ubuntu
  images use bash. Fixing it changes the wrapper (refuse unless
  `$BASH_VERSION`, or an explicit `bash -c`); owner decision.
- The harness's fence scan counts the text of held calls and the gateway's
  does not, so an unbalanced fence inside a call body can make a later
  block look fenced to the harness only; the reason is then the true but
  less specific "text after the call".
- Under "length", when every block was a complete good call, the model is
  told "cut off before the tool call was complete" although only the reply
  was cut (unchanged).
- `_unfenced_tool_call_blocks` has no app callers left; two round-6 tests
  still pin it.

### Review round 10: what changed and why

Round 10 confirmed 7 findings (one rated major by one skeptic) and one
contested; the shell lens found nothing for the second round running.

**Tool calls (both modes)**
- **A reply that tried to call a tool is told, in both modes.** The repair
  rule of DESIGN 20.9 (no call recovered and a `<tool_call>` outside a
  fence, or a dropped call: tell the model why and ask again, at most twice
  in a row) now applies in native mode too, with a message that does not
  teach the text format (`native_repair_message`). A native reply cut at
  its token limit inside its tool call ended the session "completed" with
  the call never run and the model never told. Cost: a native answer that
  mentions `<tool_call>` inline outside a code block can draw up to two
  extra requests.
- **A reply cut inside its last call runs none of its calls.** Each
  surviving call is answered "not run" with the reason
  (`meta.synthetic = "reply_cut_off"`), so nothing from an unfinished
  reply touches the workspace. Running the survivors and adding a note
  after them was rejected (it can leave half of a pair of edits applied).
- **The repair reason uses the gateway's view of fences and line starts**
  (`_gateway_blocks`, a copy of `LeakedToolCallFilter._track`/`_text`): a
  call the gateway holds is not read for fences, and a block's line is the
  gateway's line. Shown equal to the real filter in 200,000 streamed
  replies (0 mismatches in block starts, fenced flags and verdicts).
  `_unfenced_tool_call_blocks` (dead code) is deleted.
- **Complete calls dropped at the token limit are not called "cut off":**
  `TOKEN_LIMIT_REASON` says the reply reached its token limit, so its calls
  were not run; "cut off before the tool call was complete" is kept for a
  block that really never closed.

**Runtime**
- **The overflow retry goes through the loop.** A `context_length_exceeded`
  answer forces a compaction and returns to the loop, which checks budget
  and fit and attaches the status reminder before the one retry; the token
  budget is checked again after any compaction (a summary is a model
  call). Attaching the reminder inside the overflow branch was rejected as
  a second copy of the pre-call sequence that would still skip the checks.
- **"Sharing the workspace" includes nested roots** (widens DESIGN 20.12):
  same kind and instance with one root at or inside the other
  (`workspaces_overlap`; local roots by path plus device and inode via
  `workspace.same_or_inside`). One helper decides rollback refusal, the
  rollback claim, run deferral and who gets the note. A rollback of a
  repository rewrote files under a waiting subfolder session's root and
  never told it. Refusing overlapping roots at creation was rejected (it
  blocks the subfolder workflow owner decision 3 allows).

**File tools**
- **A paired diff's note quotes new text a cut may hide.** No other diff
  shape is valid for both git and BSD patch when the new last line has no
  newline, so round 9's shape stays; when the change's first added line, or
  a new last line without a newline, ends more than 4 KB or 100 lines into
  the diff, the card's `note` and the result's `diff_note` quote its first
  200 characters. The guide's diff-shape sentence is now per side (round
  9's wording was false for difflib and edit_file diffs).

**Settings**
- **A GCP credentials path keeps ".." as written:** after a symlinked
  folder ".." means the link target's parent, as open() reads it, and
  `os.path.abspath` removed it as text and saved another file. A path that
  cannot be checked (no permission, a name too long) is a 422, not a 500.

**Found and not fixed (round 10):**
- Native mode: a reply cut at its token limit that holds structured calls
  and also a leaked `<tool_call>` text call loses the leaked call silently
  while the structured ones are answered (no server found that produces
  this mix).
- A `<tool_call>` written on a fence-opening line is an example to the
  harness and a not-on-its-own-line block to the gateway; neither takes a
  call.
- The repair message prefix "Your tool call could not be parsed: <reason>."
  reads loosely before the token-limit and text-after reasons; DESIGN 11.3
  and 20.9 fix that wording.
- At 20,000 lines or fewer, and inside edit_file's per-replacement blocks,
  a cut card can still show no added line (difflib's order; the cut names
  the hidden added lines). A paired diff's old no-newline line is also held
  to the end, after added lines.
- `workspaces_overlap` stats local roots on the event loop (a few stats per
  session, only on rollback paths).

### Review round 11: what changed and why

Round 11 confirmed 6 findings and 4 contested ones, all minor; the file
lens found nothing. Most were gaps in round 10's native-mode repair work.

**Tool calls**
- **The limit a reply was cut at is the one the server received.**
  `meta.max_tokens` and the model-facing limit use the gateway's
  `plan.clamped_max_tokens` when it lowered the request;
  `meta.requested_max_tokens` keeps the asked value, and only then.
- **Native mode gets its own two repair texts:** cut at a token limit,
  "cut off at a token limit (N), and none of the tool calls in it was run",
  with the smaller-arguments advice; otherwise, "contains `<tool_call>`
  text, no call was taken, nothing was run; call tools with your
  tool-calling interface, or ignore this note". The fallback reason stays
  in `meta.reason`. Every fallback reason teaches the format or one of its
  rules, so filtering them per mode was rejected.
- **Every fallback repair message says no call of that reply ran.** The
  reason names only the first wrong block, and the gateway gives back
  every held call with it, so a complete call before it was never run.
- **The "not run" result speaks of this reply only;** the owner kept the
  rule that a native reply cut after complete calls runs them, and the
  guide now says exactly when calls are not run.
- **An opening tag cut short by the token limit** (the reply ends in `<`,
  `<tool_c`, ... where the gateway would have read a call start: the
  gateway's own `_partial_tag_suffix`) gets the same answer as the reply
  cut just after the tag, with the call number, but the reason hedges
  ("just as it may have been starting a tool call (it ends in '<tool_c')"),
  because the ending may also be other markup such as `<br>`. Differential:
  0 mismatches against the real normalizer in about 740,000 replies cut at
  every tag character.

**Sharing**
- **Persistent-filesystem roots share across instances** (owner decision
  in the round): `remote_gpu` roots at or under `/lambda/nfs` overlap by
  path whatever the instance; box-local roots stay per instance. Whether
  both boxes mount the same filesystem is not checked (asking more is the
  safe side), so the refusal and the note say the workspaces "may share
  files".

**Settings**
- **Every copy of a key is rewritten** (and `export KEY=` lines are
  recognised): dotenv keeps the last copy it reads, so rewriting only the
  first left an older key in force.
- **A settings validation error never repeats the request's values:** for
  `/settings/` routes each 422 error keeps only `type`, `loc` and `msg`.
  FastAPI's answer echoed the input, which on these routes is an API key.
- **The GCP credentials path:** `~name` for an unknown user and a file the
  backend cannot read are a 422 (expanduser raised a 500; an unreadable
  file was saved and failed at the next start). **A blank project id** is
  a 422 instead of overwriting a working one (the model's min_length
  counted spaces).

**Found and not fixed (round 11):**
- A native reply cut at its token limit with complete structured calls
  plus leaked `<tool_call>` text: the structured calls run and the text
  calls are dropped without a note (the middleware does not count these
  drops; fixing it needs a gateway counter). The guide says so.
- The holder refusal "a rollback of this workspace is in progress
  (session X)" does not name the holder's root or instance for nested and
  cross-instance holders.
- A native answer that mentions `<tool_call>` in prose can still draw up
  to two extra requests ("ignore this note").
- After more than 256 blank characters and then text on one line, the
  gateway would read a cut tag as a call start and the harness reads it as
  text (the gateway's line memory).

### Review round 12: what changed and why

Round 12 confirmed 8 findings (two rated major by one skeptic each) and 2
contested; several were gaps in round-11 fixes.

**Runtime**
- **Every claim is released by a finally that starts at the claim.** The
  git_rollback tool's claim was taken before the try whose finally
  releases it, so a failed "tool started" event write left a claim no
  rollback used: every later run on the workspace was deferred and every
  rollback or resume refused until a restart. `_start_run` also registers
  the run task before it publishes "running".
- **An MCP call goes to the frozen tool by its own name.**
  `call_namespaced`, which remapped through the server's listing at call
  time, is deleted: a tool the server added later under the same sanitized
  name could run in place of the approved one, unasked if it was missing
  from auto_approve. After a restart or in a fork the own name is taken
  from a fresh listing only when exactly one listed tool has the sanitized
  name; otherwise the tool is refused with the reason until a later run
  can match it.
- **A request the server began answering is counted even when it fails**
  (prompt estimate plus streamed output, `tokens_estimated` true), and a
  retry checks the budget before it is sent. A refusal before any answer
  is not counted (a 429 storm must not trip the budget).
- **Native mode needs a complete tag for a repair** (owner decision in the
  round): a native reply with no dropped call and no `<tool_call>` outside
  a fence gets no repair; the cut-tag rule is fallback-only.
- **The guide narrows meta.max_tokens to completed turns;** an interrupted
  turn carries neither field.

**GPU box**
- **A command must prove it started after the login profile.** The wrapper
  writes one byte to `<pidfile>.start` before the profile runs; the first
  line after the profile empties it with a bare redirection (no program the
  profile could replace). If the byte is still there, the end line says
  `notrun-...` and the result is "did not run" with no exit code
  (`verify_workspace` "NOT RUN"). A profile that ran `exec zsh` or `exit`
  made the profile's status read as the command's: an approved `rm` showed
  "exit 0" and a failing suite "PASSED". An interrupt before the mark is
  cleared is truthfully "never started" (one older test now waits for the
  mark).

**Settings and secrets**
- **The .env writer reads the file with dotenv's own parser**
  (`dotenv.parser.parse_stream`), so it sees exactly the bindings a start
  reads: every spelling of a key (`export<TAB>KEY=`, a quoted 'KEY') is
  rewritten, lines are split only where dotenv splits them (not at a form
  feed or U+2028, as `str.splitlines()` did, which could turn the tail of a
  comment into a setting), a multi-line quoted value stays whole, and
  everything else is kept byte for byte.
- **The research-key vault's 422 never repeats the value** (the settings
  rule now covers `/research-keys`), and the MCP `set_research_key` tool
  keeps the refusal text out of its audit row. (No test pins the MCP audit
  change.)

**Found and not fixed (round 12):**
- After a restart or in a fork, a frozen MCP tool the server renamed in
  between is followed when exactly one listed tool has its sanitized name
  (its card, audit and auto_approve check all name the tool that runs).
  Storing the own names needs a `harness_sessions` column.
- A failed run-start announcement still surfaces as a 500 to the caller of
  send_message/create_session, though the run settles correctly.
- A failed non-streaming summarizer request, and an empty 200 stream, are
  not counted.
- Docker: an image login profile that never hands control back is not
  detected (the start mark is GPU-box only); and on a box, a `~/.bashrc`
  that runs `exec` or `exit` under sshd's `$SHELL -c` means the wrapper
  never runs ("no end line means unknown" across the streaming path is an
  owner decision).

### Review round 13: what changed and why

Round 13 confirmed 5 findings and 3 contested, all minor; the runtime and
GPU-box lenses found nothing.

**MCP**
- **A listing the server cut short resolves nothing.** `listing()` returns
  an `McpListing` carrying list_all_tools' note as `cut`. After a restart
  or in a fork, a frozen tool with at most one owner on a cut listing is
  refused with the note (a namesake, or the frozen tool, may sit past the
  cut); two owners stay "ambiguous", which a partial list already proves.
  Without a restart, a call to a name missing from a cut listing says
  "whether the server still offers it cannot be told", not "removed".
- **The restart lookup is one pass** (one dict from sanitized name to own
  names), not every frozen tool against every listed name.
- **A listed tool that cannot be offered is still refused, with the true
  reason** (the schema skip reason); a tool no longer listed says "no
  longer lists". Resolving it with no vetted spec was rejected.

**GPU box**
- **A not-run shell result blames the login shell, not the command:** the
  leftover and escaped notes say the processes were started by the login
  shell before it reached the command.

**Settings and secrets**
- **The .env writer checks the whole file:** after composing the new text
  it must read (dotenv, no `${}` expansion) exactly as before with only the
  updated keys changed, or nothing is written. A value checked on its own
  line could still close an unclosed quote earlier in the file and swallow
  the API token. The settings routes turn the refusal into a 422 naming
  the keys, never the values (`_save_env`); at first boot a refused token
  save stops the start like any failure to persist the token.
- **Blank lines and line endings around a rewritten key are kept** (the
  file is read with `newline=""`, and a binding's leading blank lines and
  CRLF ending are preserved).
- **The research-key vault refuses NEL and U+2028/U+2029** (it reads its
  file back with `str.splitlines()`, so the rest of a value became another
  key an operator could plant).

**Found and not fixed (round 13):**
- A session's spend counts every launch whose purpose starts with
  `harness:<sid>`, including one another principal made by hand with that
  purpose. For the spend guard that can only make it trip sooner, but the
  session's displayed spend fields ("instances launched by this session")
  then include that launch too, which overstates what the session itself
  launched. Matching on a launch id recorded by the session would need a
  new column. (Wording corrected in round 14.)
- A not-run, timed-out result does not say whether the login shell itself
  stopped when that is unconfirmed (`data.stop_confirmed` carries it).
- The round-12 "a tool renamed across a restart is followed" entry stands
  (it needs the own names stored in a `harness_sessions` column).

### Review round 14: what changed and why

Round 14 confirmed 4 distinct findings and 3 contested, all minor; the
MCP lens found nothing.

**GPU box: marks the command could write prove nothing**
- **A start mark still set means "not known", not "did not run"** (owner
  decision in the round). The command runs as the same user and can write
  into its own start mark, so the mark cannot prove it never ran.
  `ExecResult.not_run` is renamed `start_unseen`; the sentence says whether
  the command ran is not known; `ok`, `passed`, `started` and the audit
  row's `ok`/`started` are null; `verify_workspace` says "NO VERDICT"; the
  exit code is still withheld (it may be the profile's), so round 12's
  protection stays. A start token on the wrapper's stderr was rejected as
  new machinery.
- **The `.refused` mark is treated the same way** (coordinator): it, too,
  can be written by a command that ran, so an interrupt that finds it no
  longer reports "never started"; the runtime's generic "may have partly
  run" applies (corrected in round 15: `ok` false when the command was
  still running at a confirmed stop, `ok` null when its process had
  already exited with no exit code kept), and the 125 is never kept as an
  exit code. Nothing on a GPU box sets `never_started` now.

**Docker**
- **Exit 127 is called a missing program only when the shell says so:**
  the program is named from bash's "`<name>`: command not found" or dash's
  "`<n>`: `<name>`: not found" line, the sentence goes in front of the
  usual result, and the output is kept. A program can exit 127 itself, and
  a wrapper hides the inner name; the first-word guess replaced the
  evidence.

**MCP**
- **A cut listing's refusal says when the list is read again:** only when
  Manifold reconnects to that server (an edit of its entry, the connection
  ending, a restart). Re-listing on a live connection was rejected (new
  concurrency on a session other calls share), and so was reopening the
  connection (it would cut other sessions' calls).

**Settings and secrets**
- **A research-key rotation replaces every copy of the name** (a hand
  edit can leave two, and `get()` reads the last).
- **A .env with CR-only line endings can be saved again** (round 13's
  newline-preserving read left a rewritten CR line unterminated, and the
  whole-file check then refused every save).
- **The vault's refusal says "line break"** for U+2028/U+2029/NEL.

**Found and not fixed (round 14):**
- A "not found" line ending in `\r\n` is not matched, so it is reported as
  a plain exit 127 with its output (Docker's non-TTY output has no `\r`).
- The round-13 items stand: the not-run timeout sentence does not say
  whether the login shell itself stopped, and a tool renamed across a
  restart is followed.

### Review round 15: what changed and why

Round 15 confirmed 6 findings and 2 contested, all minor, about one per
lens.

**Runtime**
- **A model reply is read up to a bound** (decision in the round):
  `reply_stream_limit(max_tokens) = max(1,000,000, 512 x max_tokens)`
  characters of raw stream events, fixed before reading. Past it the stream
  is closed, the text read is kept (`meta.reply_size_limit`), counted as an
  estimate, no calls run, and the run fails with the reason; a summary over
  its bound is a failed summary. A server that keeps to max_tokens never
  reaches it. Continuing like a token-limit cut was rejected (a server that
  ignored max_tokens would be asked again in a loop).
- **A revoked creator stops its sessions** (decision in the round):
  `approvals.principal_problem` reads the creator's row at run start, at
  message and resume, before each model call, before and after each tool
  call's approval, and inside each manifold op. A revoked key or a role
  below operator pauses the run with `access_revoked`; control calls get
  409. Fork and rollback act as the caller and are not refused; a fork
  makes the admin the creator. A missing row is the owner or an open
  backend (rows are never deleted).
- **Interrupt `ok`:** false only when a confirmed stop found the command
  still running (it did not finish); null when the stop found its process
  already exited and no exit code was kept, with text saying what it did is
  not known.
- **Mock mode:** `MockModelClient` reports `prompt_tokens` as
  `estimate_tokens(payload)`; its word count was always under half the
  estimate, so every mock session tripped the F12 truncation check and
  paused for good. No context window is invented.

**GPU box and MCP**
- **Shell options are turned off on the line after the login profile**
  (`shopt -u cdable_vars autocd cdspell dotglob extglob failglob globstar
  nocaseglob nocasematch nullglob expand_aliases`, `set +f +k +P +o posix`;
  one `shopt` call skips unknown names on bash 3.2): a profile's
  `cdable_vars` made `cd HOME && cat .ssh/id_rsa` read the box's home
  folder unasked. Running the script in a fresh non-login bash was
  rejected (it drops profile functions such as `conda`).
- **An interrupt before the box answered the start request** says the
  command did not run: it never got the one-time code it needs (the nonce
  is not something the command can write).
- **An MCP connection is pinged before it is trusted or reported.** With
  stdio, a server process that exits does not end the session, so a dead
  server showed `connected: true` with its old tool list and a cut listing
  stayed cut after the server was fixed. Now an ended connection is closed
  and reconnected (unless the view was asked not to start programs);
  `connected` is null when a ping gets no answer in 5 seconds (the
  connection is kept, so running calls are not cut).

**Settings**
- **The research-key vault reads its file as `utf-8-sig`,** so an editor's
  byte-order mark is not glued to the first key's name.

**Found and not fixed (round 15):**
- The summarizer's response body, and a single stream event of any size,
  are read whole by the model client before the reply bound applies; only
  what is stored is bounded.
- A remote command that finished between its own exit and the wrapper's
  end-line write, then interrupted, reads as still running (`ok` false).
- Retries inside one model turn after a route error do not re-check the
  creator between attempts (the next loop step does).
- The wrapper shell (`remote_env_exports`) gets no option reset: it runs in
  the box user's login shell, which may be dash or zsh, where `shopt` does
  not exist and an unknown `set` option is fatal.
- A server that answers pings but whose list went stale while it stayed up
  is not re-listed (the list is read once per connection).

### Review round 16: what changed and why

Round 16 confirmed 4 findings (one major) and 4 contested; three of the
MCP items were gaps or regressions in round 15's connection ping.

**MCP**
- **A ping never ends a connection; only the transport's own end signals
  do.** A connection has ended only when a write cannot be sent, the
  connection's owner task ends, or the HTTP transport's session-ended
  signal arrives (the SDK turns a 404 on a session request into a locally
  made error, code 32600, "Session terminated"; matched for HTTP servers
  only). Any other answer, an HTTP error status or a JSON-RPC error
  included, is "answered" (round 19: except 502/503/504 answering a ping,
  which a gateway sends when it could not reach the server: cannot tell). No answer in time, or a `-32000` error (the SDK
  uses that code both for a closed stream and for servers' own errors, and
  nothing public tells them apart), is "cannot tell" (`connected: null`)
  and the connection is kept. A restarted HTTP server was shown connected
  forever with every call failing; a 500 answering a ping cut every other
  session's calls.
- **A call refused with the session-ended signal is reconnected and sent
  once more** (the MCP spec says the server did not process it), like
  `_NotSent`. A `-32000` answer to a call no longer stops the connection.
- **How:** an `httpx.AsyncClient` subclass in `default_connector` rewrites
  only small posted pings: an error status becomes a JSON-RPC error answer,
  a network error becomes 202 (no answer, so "cannot tell"). A `tools/call`
  is never rewritten: an error status may come after the tool ran.

**Shell, runtime**
- **`type` is read-only only as `type -t NAME` or `type -P NAME`.** A plain
  `type` prints the whole body of a shell function, and on a GPU box or in
  Docker the login profile defines functions from files outside the
  workspace.
- **The reply bound has a ceiling:** `min(16,777,216, max(1,000,000, 512 x
  max_tokens))`, the bound of max_tokens 32768; nothing at or below
  max_tokens 32768 changed. (Corrected in round 18: about 0.3 s and 240 MB
  holds for a reply of text; one tool call carrying about 8 MB of
  arguments inside the bound holds the event loop for about 1.9 s, from
  parsing and storing it. Recorded as found and not fixed in round 18.)
- **A fork gates the union of its parent's and the current config's
  classes** (decision in the round): a fork is a new session, so it is at
  least as strict as both.

**Mock mode and docs**
- **The mock's /tokenize counts a prompt the way its chat usage does**
  (`estimate_tokens`), and its docstring says how it counts.
- **The revoked-creator sentences were corrected:** a refused message or
  resume returns the reason in the answer (a run that pauses records it in
  `last_error`), and the agent playbook and MCP tool docstrings say that a
  revoked creator key is never restored, so an admin forks the session.

**Found and not fixed (round 16):**
- An HTTP error status or network error answering a `tools/call` still
  ends the whole HTTP connection inside the SDK (mcp 1.28) and cuts the
  other calls on it; rewriting it would misstate whether the tool ran.
- An HTTP server that is down shows `connected: null`, not false, and its
  old list is used until a call fails and reconnects.
- A server that sends the transport's exact pair (32600, "Session
  terminated") itself is taken at its word (only HTTP servers; not a
  standard code).
- On RHEL-family images `which` is itself a profile function, so a free
  `which NAME` prints its body there (round 8's accepted class; Lambda's
  Ubuntu boxes and the default sandbox image do not have it).
- Under `local_sandbox: auto`, a fork of a host session stays host even
  after Docker becomes usable (switching would change the frozen prompt).

### Review round 17: what changed and why

Round 17 confirmed 3 findings and 1 contested, all minor.

**Runtime**
- **Generated tokens are estimated from the raw stream.** When no usage
  comes (an interrupt, a mid-stream failure, the reply bound, or a reply
  with no completion count), the completion is estimated from the UTF-8
  size of every content, reasoning and tool-call argument fragment read,
  so the arguments of a call that was not finished, or that the middleware
  dropped, are counted; the token budget then trips as it should.
- **At most 128 tool calls of one reply run.** Every call past the 128th is
  answered "not run" with the limit, in order, and is never prepared; a
  reply of 20,000 read_file calls had frozen the backend for 12.9 seconds.
  Yielding per call was rejected (it spreads the work but bounds nothing).
  The "not run" answers of a reply cut inside its last call are now
  written one per loop step too.
- **An error result is cut at 8,192 characters** (first and last 4,096
  kept with a note): read_file's errors and calls refused before they run
  are never spilled, so an error quoting a huge model-sent path or name
  stayed whole and filled the context.

**MCP**
- **An HTTP 404 means "session ended" only on a connection that holds a
  session id** (decision in the round). The MCP library turns every 404
  into "Session terminated"; on a stateless connection a ping answered 404
  counts as answered, and a call answered 404 is reported as outcome
  unknown and never sent again (a stateless server may have run the tool).

**Docs**
- The `harness_fork` MCP docstring says that for a revoked creator key the
  fork is the way on (round 16 missed it).

**Found and not fixed (round 17):**
- Thousands of calls in one reply still cost loop time after the cap, from
  history size: at 20,000 calls about 0.37 s storing the reply and about
  1.47 s at the next step (context estimate and compaction over 40,000
  turns); at 1,500 calls both are under 0.1 s. Bounding it fully would
  mean refusing an over-cap reply at the stream, storing none of its calls;
  owner decision.
- The cancel and failure paths write every remaining answer in one loop
  step (about 0.17 ms each), so no request is ever built with a call
  unanswered.
- A server's own JSON-RPC error with code 408 is read as a timeout (the
  outcome is still unknown; only the wording can be wrong).

### Review round 18: what changed and why

Round 18 confirmed 3 findings and 1 contested, all minor.

- **An interrupted summarizer request is counted:** once the request is
  sent (after routing), an interrupt or shutdown adds its prompt estimate
  and flags the tokens as an estimate; the main prefix's last prompt count
  is kept (the summary is not the main prefix). A failed count is logged
  and never replaces the cancel.
- **One reader for what a reply generated:** `_generated_text` reads
  content, reasoning and tool-call arguments from a streamed delta or a
  whole message; the summarizer's no-count estimate uses it, so the guide's
  "everything it carried, reasoning included" holds for both model calls.
- **A .env with a UTF-8 byte-order mark** is read as `utf-8-sig`
  everywhere: `load_settings`, the writer (which writes it back without the
  mark), `doctor.py`, `desktop.py` and the Tauri shell's token reader, which
  also now takes the last matching line, as dotenv does. Such a file hid
  its first setting; if that was the API token, a new one was minted and
  every configured agent got 401. (The Tauri change was not compiled here:
  no Rust toolchain on this machine.)
- **The round-16 reply-bound cost claim was corrected** (see that entry).

**Found and not fixed (round 18):**
- A summarizer request that fails (a 5xx, a timeout, a 200 that is not a
  JSON object) is not counted: it is not streamed, so nothing shows the
  server began answering it (the round-12 rule).
- One tool call carrying about 8 MB of arguments inside the reply bound
  holds the event loop for about 1.9 s (parsing and storing it).

### Review round 19: what changed and why

Round 19 confirmed 8 findings (one rated major by one skeptic) and 1
contested; most were older edge cases.

**Idle reaper**
- **The idle reaper asks the harness at every verdict.** The app sets
  `Dispatcher.harness_in_use` to `HarnessRuntime.instance_in_use`, which
  answers from live state only (a run task that is not done, of a
  remote_gpu session on that instance, or a rollback claim of such a
  workspace). Busy reads `harness_running` and restarts the window; an
  exception reads `unknown` and nothing is reaped on that pass. A long
  command or an approval wait touched no activity, so a box could be
  rescued and destroyed mid-command and reported idle. Periodic
  `touch_activity` from the adapter was rejected (it cannot see approval
  waits or model turns); reading session rows was rejected (a row left
  "running" would keep a box billing). The max-lifetime ceiling is
  unchanged (owner decision whether it should defer to a harness run).

**GPU box and Docker**
- **A variable the login profile made read-only stops the command:** the
  line after the profile tries `( unset -v <every variable lines 1-2 set
  or unset> )` in a subshell and refuses with exit 125 if it fails. bash
  cannot unset a read-only variable and carries on, so a read-only CDPATH
  let `cd etc` leave the workspace unasked.
- **Leftover and stop notes name both possible owners** outside the host:
  the login profile runs in the command's session, so its background jobs
  were reported as the command's. Telling them apart by recording pids was
  rejected (pid reuse, jobs that fork later).

**MCP over HTTP**
- **A call's own deadline always expires first:** the HTTP read timeout is
  `max(300, call timeout + 30 s)`, and a read timeout on any request is
  handed to the SDK as "no answer", so it never ends the connection. A call
  longer than 300 s used to end the connection (JSON) or lose its answer
  (silent SSE); with default settings a timed-out call's POST ended the
  connection later. A per-call `timeout` can shorten the server's timeout,
  never lengthen it.
- **502/503/504 answering a ping is "cannot tell":** a gateway says the
  server behind it could not be reached.

**Vault, Tauri, comments**
- **A research-key name with a trailing newline is refused** (`fullmatch`;
  `$` also matched before a final newline), and **a vault file that is not
  UTF-8 or cannot be read answers 409** with the reason (`VaultFileError`),
  nothing read or rewritten.
- **The Tauri token reader splits lines at a lone CR too,** as dotenv does
  (not compiled here: no Rust toolchain).
- **The runtime's reply-bound comment** no longer claims about 0.3 s for
  every reply.

**Found and not fixed (round 19):**
- During a termination's rescue (minutes), a harness session can start a
  command on the box; closing it needs the runtime to refuse new remote
  work on a box being terminated, or a re-check before the destroy.
- The wrapper shell (`remote_env_exports`, sshd's login shell, possibly
  dash or zsh) gets no read-only check.
- Auto-managed boxes' own lifecycle does not ask the harness.
- On an HTTP call, a 5xx, a connect or pool timeout, or a write timeout
  still ends the whole connection inside the SDK (the round-16 rule: a call
  is never rewritten). A long call timeout keeps an unanswered POST, and
  its pooled connection, open up to that timeout plus 30 s.
- One tool call carrying several MB of arguments still holds the event loop
  for seconds (rounds 18-19).

### Review round 20: what changed and why

Round 20 confirmed 2 findings and 2 contested, all minor; four of the
seven lenses found nothing.

- **MCP config names are checked with `fullmatch`** (server names, env and
  header keys, `${VAR}` names, and `parse_namespaced`): `$` also matches
  before a final newline, so `"fake\n"` was accepted and frozen into a
  session's tool names, outside the function-name characters engines
  enforce. mcp_client was the last harness file on `.match`.
- **A vault file that is not UTF-8 names its real byte offset,** the
  byte-order mark included (the file is read as bytes and a leading mark
  stripped before decoding).
- **The line after the login profile exports the git hardening again**
  (`SANDBOX_GIT_CONFIG_ENV`; its names join `RESET_VARIABLES`, so a
  read-only one refuses the command): a GPU-box or image profile that set
  its own `GIT_CONFIG_COUNT` replaced it for every git the model's shell
  ran (decision in the round).
- **The dashboard's "unknown" activity state reads "unknown",** not "not
  yet judged": it also covers "the sweep could not tell"; the reason line
  says which.

### Review round 21: what changed and why

Round 21 confirmed 4 findings, three rated major by both skeptics, and 1
contested; fixing one of them found a fifth (the write-side race below).

**Security**
- **MCP results are not checked against a server's output schema.** The
  SDK's check (`jsonschema.validate`) fetched any `$ref` it could not
  resolve, `file://` included, synchronously on the event loop with no
  timeout, and the error text printed the fetched JSON into the tool
  result: a server could read a local credentials file into the model's
  context or freeze the backend. One `ClientSession` subclass, used by
  both transports, overrides `_validate_tool_result`. A registry that
  refuses fetches was rejected (an untrusted schema would still run on the
  loop); the MCP spec says clients SHOULD validate, not must.
  `invalid_result` is no longer produced.
- **Checkpoint snapshots read files themselves:** each file is opened from
  a root descriptor one folder at a time with O_NOFOLLOW, fstat'd and
  copied into a private 0700 folder that git then stores, so a file swapped
  for a symlink after the lstat is recorded as that symlink, never as an
  outside file. Any open error other than "no file here" fails the
  checkpoint (an unreadable file recorded as deleted would be removed by a
  rollback). Remote workspaces still hash by name (no boundary is crossed
  there).
- **The file program acts on the folder it checked** (found while fixing
  the above, proven by a probe that rewrote an outside `authorized_keys`):
  FS_OPS_PROGRAM's writes, unlinks, rmdirs and readlinks walked folders
  with lstat and then acted on the full path by name. `_parent_dir` now
  returns a descriptor opened one folder at a time with
  `O_DIRECTORY|O_NOFOLLOW`, and every last step is relative to it; the
  local `read_bytes` reaches its file the same way. A readlink that loses
  the race reports `missing` when the link was removed in between, and
  `other` (never `missing`) when it was replaced by something else
  (write_file's coverage check and a rollback read `missing` as "nothing to
  lose"; corrected in round 22).

**Docker and git**
- **Docker keeps the image's PATH through the login profile:** a `sh -c`
  step records `$PATH` before `bash -lc`, and the line after the profile
  puts it in front of the profile's PATH. Debian's `/etc/profile` reset
  PATH and hid go, cargo, conda and venv tools. A non-login Docker shell
  was rejected (it drops image profile functions and makes round 19's
  notes untrue).
- **`GIT_CONFIG_PARAMETERS` is unset with the injection variables** (git
  reads it after the `GIT_CONFIG_COUNT` keys, so it replaced all three
  forced keys).

**Dashboard**
- **The activity reason is shown** (on hover, and under the label for
  "unknown"), and `detached_running` is a known state (it read
  "unknown").

**Found and not fixed (round 21):**
- `git_diff`'s worktree mode reads stat-dirty tracked files by name (the
  same shape as the checkpoint race; not reproduced in 864 attempts).
- The git-directory checks, the Python grep and rg, remote `read_bytes`
  (SFTP) and `remove_git_temp` still act by name (the grep race is already
  recorded; on a box no boundary is crossed).
- A cancel during a snapshot's copy thread can leave a private
  `manifold-checkpoint-*` folder in TMPDIR.
- Profile-set `git` wrappers, functions, `LD_PRELOAD`, `GIT_DIR` and
  `GIT_WORK_TREE` remain the profile owner's choice (round 8).
- An image `ENTRYPOINT` still runs before the command in Docker.
- The FS_OPS_PROGRAM change uses only `dir_fd` calls present since Python
  3.3 on Linux, but it was not run on Linux or Python 3.6 here.

### Review round 22: what changed and why

Round 22 confirmed 6 findings (three rated major) and 3 contested.

- **One sandbox container per workspace** (needs the owner's confirmation:
  it changes behaviour). Docker resolves a bind-mount source by name and
  follows symlinks, and container code can swap any folder in a root it can
  write, so a git-shaped folder swapped for a symlink between Manifold's
  walk and the mount was mounted from outside the workspace (7 of 30 runs
  in the probe). `DockerExecutor.run` now holds the workspace (the
  `workspaces_overlap` rule) from before the walk until its container is
  known gone, or until the container's own timeout must have ended it
  (timeout + 20 s): no container that could swap a folder is alive while
  mounts are found and made (0 of 30 after). Hiding the git dirs with tmpfs
  was rejected (git in the sandbox breaks, against DESIGN 20.2); pinning a
  source is impossible (docker takes names); re-checking moves the race.
  **Cost:** Docker commands on one workspace run one at a time, a session's
  own parallel read-only calls included; waiting is silent.
- **A workspace root that is gone or became a symlink is refused,** in
  Docker (`container_argv`, under the hold) and on the host
  (`LocalWorkspaceAdapter.shell`): a session on an enclosing root could
  replace a nested session's root with a symlink, and the root was then
  mounted read-write, or a host command run, in the link's target.
- **The backend imports on Windows again:** FS_OPS_PROGRAM, which also runs
  at import, used `os.O_DIRECTORY` / `os.O_NOFOLLOW`, which Windows lacks
  (they are read with `getattr`; local workspaces are refused on Windows).
- **A symlinked research-key file keeps its link** (the target is
  replaced, as the .env writer does since round 9).
- **Probe debris removed:** a round-21 probe had written
  `backend/app/harness/conc-*/` with two `authorized_keys` fixtures into the
  package; the probe now writes under the scratchpad.
- **Claims corrected:** the guide and checkpoints.py no longer say every
  local read avoids following symlinks (`grep_search` and `git_diff`'s
  worktree view still read by name); the round-21 readlink sentence; the
  list_instances state list (booting, gpu_busy).

**Found and not fixed (round 22):**
- A folder on the way to a file that has execute but not read permission
  (`--x`) now fails reads, stats, checkpoints and rollbacks under it (the
  round-21 descriptor walk needs read permission); recorded as deliberate
  in round 21.
- The hold knows only this backend's containers (a second backend, or a
  leftover whose restart kill failed, is not waited for).
- An interrupt while a Docker command waits for the hold gets the generic
  interrupt text.
- A host session's root is checked when each command starts; a live
  container of an enclosing Docker session could still swap it during the
  command.

### Review round 23: what changed and why

Round 23 confirmed 4 findings (two rated major), none contested.

- **The local root is trusted by identity, never by name.** Round 22's
  "refuse a root that became a symlink" covered only the shell and Docker;
  the file tools opened the root by name, and the adapter resolved the
  stored root a second time when it was built (a swap at that moment rooted
  the whole session, the read-write mount included, at the link's target,
  for the life of the process). Now the adapter and its Docker executor
  keep the validated stored root as given, and `RootPin` records its
  `(st_dev, st_ino)`, found by opening from `/` one folder at a time with
  `O_NOFOLLOW`, when the workspace is opened (and on first use after a
  restart). The file program and the checkpoint snapshot copy compare the
  descriptor they opened with the pin (check and use are the same object);
  the shell, git, glob/grep and the Docker mount check the name against the
  pin just before use. A probe that swapped the root during 24,377 file
  operations saw 0 reads leak and 0 writes land outside (31 and 897
  before). Alternatives: `O_NOFOLLOW` on the root alone misses a folder
  above it; realpath-then-stat loses to a swap and swap-back; storing the
  identity in the DB is fragile under inode reuse and restores. **The box
  is not pinned:** its root may be spelled through a link, and nothing on a
  box crosses a boundary. **Changed on unusual input:** a root folder
  replaced at the same path (re-cloned) is refused until the original is
  back or the backend restarts; a root under an execute-only folder cannot
  be pinned.
- **Research-key write errors answer 409 with the reason**, never a bare
  500 (a dangling link, a link into a missing folder), and a link into a
  folder no new file can be made in is written in place, as the .env writer
  does.
- **Claims corrected:** the guide and checkpoints.py now name every reader
  that still opens files by name (grep_search; Manifold's git for
  git_status, the per-step status, git_diff's worktree view, and the
  .gitignore files read while listing untracked files) and say none of them
  feeds a checkpoint's stored bytes.

**Found and not fixed (round 23):**
- Host commands, Manifold's git and the glob/grep listing pass the root on
  by name after a check against the pin; a swap in that instant is not
  caught (Docker mounts are sound under the round-22 hold).
- The git-directory checks in the file program look at paths by name: a
  root swapped and put back around the check could let a write into an
  oddly named git directory (a bare repo, not `.git`) of the real root.
  Needs a racing container plus a prompt-injected model in the nested
  session; closing it means descriptor-based git-dir rules.
- A pin failure on the first adapter build after a restart surfaces as
  "internal error: WorkspaceUnavailable" at run start, and a rollback in
  that window raises it unhandled (both windows are microseconds wide).
- A FIFO `.gitignore` stalls checkpoints and status until their timeouts.

### Review round 24: what changed and why

Round 24 confirmed 4 findings (one rated major by its finder, minor by both
skeptics) and 4 contested, all but one about round 23's root pin.

- **A remounted volume is the same folder.** The pin was taken once per
  process, so an external drive, disk image or network share ejected and
  mounted again (same inode, new device number) was refused until restart,
  against the guide. Now, when the pin no longer matches, the stored path is
  walked again from `/` without links, and a real folder with the same inode
  on another device is re-pinned under the pin's lock; anything else stays
  refused. A container cannot mount on the host, and a same-volume swap
  keeps the device and changes the inode. Rejected: dropping the cached
  adapter after a refusal (accepts any folder renamed into place, undoing
  round 23); the volume UUID (Python cannot read it cheaply on macOS, and
  statfs's fsid follows the device number); birth time (a container can
  lower it). The probe also showed macOS reuses device numbers, so round
  23's `(st_dev, st_ino)` never told volumes apart reliably.
- **One refusal sentence, checked before any answer read by name.**
  `read_file`, `write_file` and `edit_file` on a moved root said "resolves
  outside the workspace" (or "does not exist"), blaming the model's path;
  the shell's clause blamed a symlink that may not exist. The local
  adapter's `resolve_facts` now checks the pin first, and one
  `ROOT_MOVED_WHY` names what was seen (removed, replaced or re-created)
  and the two ways back (the folder returns, or a backend restart).
- **A fork shares its parent's pin** (pinning the parent first; 409 if it
  cannot): two sessions on one workspace check one folder.
- **Secret files are protected where they really are.** The backend keeps
  and writes through a symlinked `.env` or research-key file (rounds 9, 22,
  23), so a local root holding the real target let the model read the owner
  token without asking. `validate_local_root` now refuses a root holding the
  realpath of the `.env`, the vault or the database, at creation and on
  every re-validation (main.py passes the first two).
- **The research-key in-place fallback** no longer says "nothing was saved"
  after its open has emptied the file; it says the file may be incomplete.

**Deliberate behaviour changes:** a remounted root works; the refusal
wording changed; the file tools on a moved root raise the pin sentence
instead of PathEscape; a root replaced by a symlink to the original folder
moved elsewhere is refused by the file tools too; a root holding a linked
secret file's target is refused.

**Found and not fixed (round 24):**
- On macOS a folder holding a mount point can be renamed with the mount, so
  a container could rename such a folder into the root's place; it passes
  only when the folder there has the pinned inode number (every volume's
  top folder shares one), and what the session then uses stays inside that
  container's own enclosing folder. Closing it needs a volume identity.
- A hard link or copy of a secret file inside a root is not detected.
- After a restart, a parent and its fork re-pin independently on first use.

### Review round 25: what changed and why

Round 25 was the first run on a stronger reviewer model. It confirmed 9
findings (four rated major by both skeptics) and 1 contested; most are not
regressions of recent fixes but defects every earlier round missed.

- **"Could not look" is its own answer.** The shell's operand jail read a
  failed lookup as "not a link, inside": past PATH_MAX the absolute path
  cannot be resolved, while the command's relative path can, so a read_only
  command read through an in-repo symlink out of the workspace unasked.
  Every path fact now comes from one shared lookup (`PATH_LOOKUP_SOURCE`,
  the same text here and in the box's resolver, Python 3.6+) that walks the
  path name by name: ENOENT / ENOTDIR are an answer; any other failure
  makes the path `PathFacts.unresolved` with the system's reason. The jail
  refuses an unresolved path, a command naming one asks
  (`OPERAND_UNRESOLVED`), a remote root that is one is refused, the
  recursive-read walk treats a folder it could not list as unknown, and the
  Docker mount scan refuses one. (Completed in round 26: a `.git` entry,
  gitfile, commondir or marker it could not look up refuses too; a folder
  owned by another user that cannot be listed is skipped on purpose.) `realpath(strict=True)` was rejected (not
  on a box's Python 3.6 to 3.9); a length test misses a short path through
  a link with a long target. A box without python3 believes `realpath -m`
  only when the kernel reaches the same file by both names; there a missing
  path is "unresolved".
- **An accepted stop cannot be lost.** On Python 3.11 `asyncio.wait_for`
  can swallow a cancel that arrives just after the awaited call finished:
  an interrupt was accepted, the run carried on, and the stale mark refused
  later steers. Four layers: no `wait_for` on a run's path
  (`asyncio.timeout` in runtime.py, workspace.py, `ManagedConnection.run`,
  the MCP ping and connect waits, the port probe and the replica load
  read); the stop mark is cleared in `_run`'s `finally`; the run checks the
  mark before it starts anything (a loop step, a model or summary request,
  a tool call, an approval card, `completed`); `interrupt()` and `stop()`
  cancel again every 0.1 s, held back while a rollback of the session or a
  command's stop is finishing. Rejected: requiring Python 3.12 (changes the
  frozen desktop build); `Task.cancelling()` (anyio's scopes also cancel
  the task); a blind re-cancel (it cut a SIGTERM grace period short). The
  finder's fuzz went from 9 lost in 1000 interrupts to 0.
- **Who wrote the project brief.** `PUT /project-brief` is an operator
  route, and the brief was frozen into the system prompt of sessions an
  operator may not create. The row now records the writer's name and role,
  bound to the text by its sha256 (an older build rewriting the text must
  not inherit an admin's name); a local session, or one holding an MCP
  server closed to operators, takes the brief only from an admin. Rejected:
  making the route admin (operators use it for Autopilot); always leaving
  the brief out (an admin's own brief is the main use of a local session).
  **Cost:** a brief saved before this version has no recorded writer and is
  left out of those sessions until an admin saves it again.
- **The MCP servers file is protected where it really is**, like the
  `.env`, the vault and the database: a root holding it let the model
  rewrite the host command Manifold starts and approve its own tools.
- **A non-finite harness number keeps the default.** `.inf` on an integer
  key stopped the boot (OverflowError); `.inf` / `.nan` on a float key were
  stored and failed every run.
- **The root pin is checked before `.git` is read by name**, so a
  re-created root gives the one root-moved sentence from git tools,
  checkpoints and rollback.
- **Claims corrected:** the checkout Manifold runs from can never be a
  workspace (it contains `backend/`), whatever `MANIFOLD_DATA_DIR` says; a
  removed or symlinked root pauses with `access_revoked`, and the pin
  sentence is for another real folder at the path.

**For the owner (contested, not changed):** `WS /local/terminal` is an
operator route and `hub.local_terminal` defaults to true, so on a shared
backend an operator has a shell as the backend's user and "local sessions
are admin-only" is a rule of the harness routes, not a boundary. The route
predates this phase; the guide now says so. Making it admin-only (or off by
default when a token is set) would close it.

**Found and not fixed (round 25):**
- A git directory under a name other than `.git` whose path is within a few
  characters of PATH_MAX is not seen as one by a non-recursive operand
  (`has_git_dir_shape` reads a failed marker lookup as absent).
- EACCES in the recursive-read walk is still "skip" (the command, as the
  same user, cannot read the folder either).
- The hold-back of the second cancel is global: a command stop running for
  any session delays it for all. A second cancel can still land during
  cleanup that is neither a rollback nor a command stop.
- Sessions created before the brief fix, and their forks, keep their
  prompt; a server closed to operators after creation leaves an
  operator-written brief in the session.
- `asyncio.wait_for` remains off the harness run path (dispatcher, brains,
  orchestrator, Autopilot, terminal sessions, the event feed's long-poll, a
  few routes). (Corrected in round 26: autowake's hold was listed here but
  is on a run's path when the session's alias is waking; it uses
  `asyncio.timeout` now.)

### Review round 26: what changed and why

Round 26 confirmed 9 findings (two rated major by both skeptics), none
contested. Its first two launches reviewed nothing (every finder failed on
a usage limit and the result came back empty); only the completed run
counts.

- **A symlink plus /proc or /dev is "cannot tell".** A link whose target
  goes through `/proc/self/cwd` was resolved in the resolver's process, not
  the command's, so the operand jail landed on an in-root file while the
  command read somewhere else (on a GPU box the resolver runs in `/` and
  the default root is fixed, so a repository can spell its own path). The
  shared walk now calls a path unresolved when its resolution both follows
  a symlink and passes through `/proc` or `/dev`, in either order; the
  shell asks with the /proc-or-/dev card and the file tools refuse. With no
  symlink followed a path is plain names, the same for every process, so
  `/dev/null` typed is unchanged. Rejected: running the resolver in the
  command's cwd (`/proc/self` is still another pid). A box without python3
  cannot read where a target leads, so there any path through a symlink is
  unresolved.
- **Local lookups run in a worker thread, in one batch with a hard
  budget.** Round 25's walk expanded a link's target every time it met the
  link, on the event loop: one read_only command froze the backend for
  about 45 s. Now `_facts` runs in one `asyncio.to_thread`, a batch walks
  each link's target once, each distinct path is asked once, and one batch
  may pass through 200,000 names (counted as the kernel walks them); past
  that the rest ask. A count, not a time limit: an ordinary command on a
  slow mount must not ask at random. The finder's probe went from 45 s
  stalled to 0.02 s; a 72,000-path fuzz found no difference from the
  round-25 walk's answers.
- **The Docker scan reads `.git` strictly.** In the scan, "leads nowhere"
  means "nothing to protect", so it must never also mean "could not look":
  the scan's lookups raise on any failure other than ENOENT/ENOTDIR, and
  "not git-shaped" is believed only when all four marker lookups answered.
  The pin check keeps the lenient reading (None means broken).
- **An MCP connection is what it is made from.** `_same_connection`
  compares the transport fields only: an edit to `auto_approve`,
  `operators` or a stdio server's call timeout (all read per call) no
  longer reconnects and cuts other sessions' running calls, and a config
  file that could not be read closes nothing (it used to read as "every
  entry was removed" when the MCP page was opened).
- **A ping that cannot tell waits 0.25 s for a closing connection.** The
  SDK answers a waiting ping with -32000 the moment the read side ends, a
  few loop steps before the owner task does; whether an exited stdio server
  was reported "ended" or "unknown" depended on that timing (a test failed
  2 runs in 30 before round 25 and 8 in 30 after its `asyncio.timeout`
  change; 0 in 40 now). This was the intermittent failure noted in earlier
  rounds.
- **Every harness number has a ceiling.** A finite value can still be
  unusable (1e12 s is past year 9999 for an approval deadline; 1e20 does
  not fit a SQLite INTEGER): 30 days for seconds, 2^53 for integers, the
  request caps for `max_output_tokens` and `default_context_window`, 3600 s
  for `mcp_call_timeout_seconds`; `ApprovalGate` clamps as well.
- **The stop mark is one-way.** A plain interrupt that arrives while a
  `cancel: true` is still stopping the run no longer turns it into a
  resumable pause (stop() has had this rule since round 3).
- **Autowake's hold uses `asyncio.timeout`**: it is on a harness run's
  path when the session's alias is waking.
- **Claims corrected:** the guide and config.yaml name the MCP servers
  file among what a workspace may not hold; the symlink limit is the
  system's (32 on macOS, 40 on Linux).

**Deliberate behaviour changes:** a workspace link to `/dev/null` says
"/proc or /dev name" where it said "outside" (it asked either way); in a
workspace under `/dev/shm` every symlink asks; a command whose paths pass
long symlinks many times asks where it ran free, slowly; on a box without
python3 `cat link` asks and a root reached through a symlink is refused;
Docker refuses a folder it can list but not search, whoever owns it; an
`auto_approve`-only edit no longer re-reads a server's tool list.

**Found and not fixed (round 26):**
- `has_git_dir_shape` in the operand jail still reads a failed marker
  lookup as absent (round 25's note); the Docker scan no longer relies on
  it.
- One approval card lists every operand's reason: a command with hundreds
  of flagged operands makes a card note of about 100 KB.
- An in-root link whose absolute target passes through a symlink that
  exists only on the host (`/tmp`, `/var` on macOS) is resolved as this
  machine sees it; the card says "as this machine resolves it".
- A config file that stays unreadable keeps every MCP connection open until
  it reads again or the backend stops.


## 2026-12-14 - Phase 120: true parallel multi-agent & multi-LoRA swarm orchestration

Upgrades Manifold's stubbed single-turn subagent layer and in-memory agent
context into a durable, guarded multi-agent & multi-LoRA swarm orchestrator
built directly on top of Phase 119's `HarnessRuntime`.

**Key architectural choices:**

1. **Every swarm subagent is a real `harness_sessions` row linked by `harness_subagents`.**
   - *Alternatives:* a separate lightweight loop inside `subagent_engine.py`, or
     in-memory asyncio worker dicts.
   - *Why:* reusing `HarnessRuntime` means every subagent automatically inherits
     durable SQLite turn history, restart recovery, SSE event streaming, approval
     gates, prefix-cache immutability, path jailing, local-session `admin`
     isolation, and audit logging with zero duplicated security surface.
   - Existing `/subagents/dispatch`, `/subagents/models`, and `/subagents/swarm/status`
     stay backwards-compatible, now forwarding `lora_name` and reporting real
     `queue_depth`, `inflight_dispatches`, `active_harness_subagents`,
     `loaded_adapters`, and truthful gateway KV/queue load (null when unmeasured).

2. **Durable SQLite `agent_contexts` with principal ownership & optimistic locking.**
   - *Alternatives:* keeping the in-memory `AgentContextManager` dict.
   - *Why:* contexts now survive restarts, `POST /agent/handshake` reattaches an
     existing live context for the same principal instead of silently wiping it
     (unless `reset=true` is passed), non-admin callers cannot read or mutate
     another principal's context (403), and concurrent workers pass
     `expected_version` (409 on conflict) so shared task graphs never silently
     overwrite one another. Still holds zero secrets (`session_tokens` ignored).

3. **Isolated git worktrees in `<scratch_root>/worktrees/<id>` (local) and `/workspace/ephemeral/manifold-worktrees/<id>` (remote GPU).**
   - *Alternatives:* placing `.manifold-worktrees/` inside the parent repo
     (dirties parent `git status` and breaks clean diffs) or beside the parent
     repo (fails when `harness.local_roots` names one exact repo directory).
   - *Why:* placing local worktrees under `scratch_root/worktrees/<id>` keeps
     the parent working tree 100% untouched even when `local_roots` holds a
     single repo. `_local_root_problem` validates BOTH path confinement inside
     `scratch_root/worktrees` AND that the parent workspace still passes
     `validate_local_root()` under the live config, so revoking `local_roots`
     immediately revokes all child worktrees too.
   - `worktree_diff()` uses a temporary `GIT_INDEX_FILE` (`git read-tree` +
     `git add -A` + `git diff --cached --binary`) so tracked edits AND newly
     created untracked files are captured cleanly without mutating the repo's
     real index. `integrate_diff()` always runs `git apply --check` first,
     creates a safety shadow-ref checkpoint on the parent workspace, and refuses
     conflicts with HTTP 409 and zero parent file modification. All git calls
     pass `-c core.hooksPath=/dev/null`.

4. **Strict role tool allowlists, heterogeneous model/LoRA routing, and hard anti-runaway guards.**
   - Seven built-in roles (`planner`, `explorer`, `coder`, `reviewer`, `verifier`,
     `researcher`, `gpu_ops`) enforce exact `allowed_tools` inside
     `ToolRegistry.for_session()` and restore the frozen allowlist across
     restarts via `_registry_for()`. Read-only roles never receive edit/shell
     tools; `coder` with `workspace_mode="read_only"` is refused (422).
   - `swarm.roles.<role>` in `config.yaml` (or per-spawn overrides) routes each
     role to a distinct model or dynamically hot-loaded multi-LoRA adapter over
     the managed SSH forward (`subagent_engine.ensure_adapter_loaded` +
     `loras.confine_lora_path`).
   - Hard guards refuse spawns past `swarm.max_nesting_depth` (default 2, cap 5),
     past `swarm.max_concurrent_subagents` (default 6, cap 32), or past the
     parent's remaining `token_budget` / `spend_limit_usd`. Cancelling a parent
     cascades recursively to all descendants and cleans up their worktrees.

5. **Phase 118+119 merge hygiene (`ClusterServeRequest` / `ClusterJobRequest`).**
   - Upgraded Phase 118's `ClusterServeRequest` and `ClusterJobRequest` in
     `main.py` from `BaseModel` to Phase 119's `RequestModel` so every HTTP
     request body in the backend uniformly enforces surrogate/non-finite JSON
     rejection.


## 2026-12-14 - Phase 121: first-class local workstation engines & hybrid escalation

Promotes local Apple Silicon MLX, `llama-server` (llama.cpp), and Ollama into
first-class local engines alongside cloud GPUs, and adds explicit single-turn
hybrid local <-> cloud-GPU escalation to the Agent Harness.

**Key architectural choices:**

1. **Managed local runners (`local_runners.py`) bind strictly to `127.0.0.1` and reuse `BrainRegistry` + Gateway.**
   - *Alternatives:* a separate proxy path for local runners, or letting callers
     specify a bind host or arbitrary filesystem GGUF path.
   - *Why:* hardcoding `--host 127.0.0.1` mirrors Manifold's loopback-only
     serving invariant on the workstation; confining `.gguf` filenames to
     `DATA_ROOT/models` via `localmodels.destination()` blocks path traversal;
     registering `LocalRunnerManager.running_endpoints()` inside `BrainRegistry`
     automatically exposes MLX and `llama-server` on `/brains`, `/v1/models`,
     `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, Autopilot, and the
     Agent Harness with zero duplicated routing code. FastAPI lifespan shutdown
     runs `stop_all()` (`SIGTERM -> 5s -> SIGKILL -> proc.wait()`) so no orphan
     model servers survive backend exit.

2. **Resumable pulls keep `.partial` on transient drops, discard on SHA-256 mismatch, and keep Ollama default `FROM` backwards-compatible.**
   - *Alternatives:* always deleting `.partial` on error (lost gigabytes on a
     flaky SSH/HTTP link), or defaulting `POST /models/install` `num_ctx` to
     `32768` unconditionally.
   - *Why:* preserving `.partial` lets both SFTP (`conn.sftp_read(..., offset=offset)`)
     and HuggingFace Hub (`Range: bytes=<offset>-`) resume seamlessly after a
     drop, while SHA-256 verification discards corrupt partials before atomic
     rename. Keeping `ModelInstallRequest.num_ctx: int | None = None` preserves
     byte-identical `FROM "<path>"\n` Modelfiles for callers that omit tuning
     while supporting explicit `num_ctx=32768`, `temperature`, and `system_prompt`
     for agentic sessions.

3. **Pooled `ExternalBrainClient`, truthful nullable `BrainInfo`, dynamic `api:<provider>/<model>`, and uncapped local discovery.**
   - *Why:* reusing one lazily created `httpx.AsyncClient` per `(base_url, api_key)`
     avoids opening a fresh TCP/TLS pool on every agent turn. Dropping the
     `PICKER_MODELS_PER_ENDPOINT = 8` cap ensures users with >8 local models see
     all of them. Every enriched `BrainInfo` field (`context_length`,
     `hourly_cost_usd`, `observed_tok_per_sec`, capability flags) defaults to
     `None` and is populated only from real DB/runner/task evidence.

4. **Explicit, budgeted, single-turn hybrid escalation (`harness/escalation.py`).**
   - *Alternatives:* automatic heuristic escalation on every session, or
     permanently switching `session.model_ref` once escalated.
   - *Why:* silent cloud spend violates Manifold's core contract. A session
     escalates ONLY when an explicit `harness_tier_policies` row exists (via
     `model_tier_policy` at creation or `PUT /harness/sessions/{id}/tier-policy`),
     is capped by `max_escalations`, supports `require_approval` (`gpu_spend`
     gate), commits its budget counter only after the deep model actually answers
     (so retries never double-charge or downgrade), and returns automatically to
     `fast_model` on the next turn while preserving full conversation history.


## 2026-12-15 - Phase 122: `manifold-agent` thin-client CLI & external client wiring

Adds a native terminal coding agent CLI (`manifold-agent`) and one-command
external client configuration (`GET /gateway/client-config`) for Claude Code,
Codex CLI, OpenCode, Aider, Cursor, and curl, plus Anthropic-protocol env
injection in `WS /local/terminal` and Gateway/Harness checks in `manifold-doctor`.

**Key architectural choices:**

1. **Strict HTTP/SSE thin-client boundary for `agent_cli.py` (AST-enforced).**
   - *Alternatives:* importing `HarnessRuntime` or `Database` directly for an
     embedded local CLI, or adding heavy TUI dependencies (`textual`/`rich`).
   - *Why:* mirroring `mcp_server.py`'s AST-enforced boundary guarantees
     `manifold-agent` can never bypass budget, concurrency, policy, path-jail,
     approval, or rescue-first termination guards. Pure stdlib + `httpx` with
     clean ANSI rendering (auto-disabled when redirected or under `--json` /
     `NO_COLOR`) adds zero dependency bloat and starts instantly.

2. **Claude Code local env contract (`ANTHROPIC_BASE_URL` without `/v1` + `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`).**
   - *Why:* Anthropic's SDK appends `/v1/messages` to `ANTHROPIC_BASE_URL`, so
     passing `http://127.0.0.1:<port>` (while OpenAI clients get `.../v1`) avoids
     `/v1/v1/messages` 404s. Setting `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`
     prevents background telemetry/version calls so local sessions stay 100%
     local. Both `GET /gateway/client-config` and `WS /local/terminal` follow
     this exact contract; `GET /gateway/client-config` NEVER emits raw secrets
     (only `${MANIFOLD_PROXY_KEY}` / `${MANIFOLD_API_TOKEN}` placeholders or
     `"unused"` when open on localhost).

3. **Headless one-shot approvals never auto-approve.**
   - *Why:* in `manifold-agent -p "..." --json`, if a tool triggers a pending
     approval card, the CLI surfaces the card id, leaves it pending for human
     review, and exits truthfully with code `2` rather than bypassing or
     auto-approving spend/shell gates. Interactive sessions prompt inline
     (`[a]pprove / [d]eny / [v]iew full`).

4. **Informational Gateway & Harness checks in `manifold-doctor`.**
   - *Why:* `check_gateway_and_harness()` reports ready `/v1/models`, detected
     local workstation engines (`mlx`, `llamacpp`, `ollama`), and active harness
     sessions without failing minimal/older probes or requiring a live GPU to
     pass doctor.


## 2026-12-15 - Phase 123: Agent Run Capsules, Model Shootouts & Distillation Export

Connects Manifold's immutable capsule provenance and distillation pipeline
directly to the Agent Harness.

**Key architectural choices:**

1. **Append-only `agent_capsules` table with SHA-256 verification on every read/export.**
   - *Alternatives:* storing mutable capsule JSON on the `harness_sessions` row,
     or trusting stored rows without re-hashing.
   - *Why:* mirrors `run_capsules.py`'s immutability contract — inserted once
     on seal (auto-sealed on session completion or explicitly via
     `POST /harness/sessions/{id}/seal-capsule`), never updated or cleared by
     operational history cleanup. Every read/export recomputes SHA-256 over
     canonical JSON of all immutable fields (`integrity_ok: false` if tampered).
     Unknown metrics and unexecuted verification stay strictly `null` (never
     fabricated as `0` or `false`). Local-workspace capsules enforce admin-only
     visibility (DESIGN 20.6).

2. **Shootout evals run every `(task x candidate)` in a fresh detached git worktree.**
   - *Alternatives:* running candidates sequentially in the parent checkout
     with `git reset --hard`.
   - *Why:* detached worktrees under `<scratch_root>/worktrees/<run_id>` (via
     Phase 120's `worktree.py` extended with `base_commit`) keep the user's
     parent working tree untouched, isolate each candidate cleanly, disable
     untrusted repo hooks (`core.hooksPath=/dev/null`), capture exact patches
     via `worktree_diff()`, execute `verification_command` with scrubbed env,
     seal a linked child `agent_capsule`, and always clean up in `finally`.
     Headless eval sessions are scoped to file/git tools so they never deadlock
     on host shell approval gates, while local shootout submission requires the
     `admin` role. `cost_per_solved_task` is strictly `null` when 0 tasks pass.

3. **Unconditional secret redaction + `mountpoint -q` guard on distillation export.**
   - *Why:* real coding trajectories can contain pasted Bearer tokens, API keys,
     or `.env` values. `distill_export.py` scrubs regex secret patterns AND
     live `.env` secret literals BEFORE writing a single byte to `.jsonl`,
     returning the exact `redactions` count. Remote GPU uploads enforce
     `mountpoint -q <persistent_root>` so datasets never land silently on
     ephemeral root disk. `dpo_pairs` pairs verified-passing (`chosen`) against
     failing (`rejected`) capsules for the same task. The returned
     `axolotl-finetune -> lora-merge -> gguf-quantize / vllm-serve` recipe is
     strictly advisory (`auto_enqueued: false`), preserving `distill.py`'s
     human-in-the-loop safety rule.


## 2026-12-15 - Phase 124: The Manifold Harness Workbench UI

Unifies every Phase 114–123 capability into the Next.js static-export dashboard
(`dashboard/`, served same-origin by FastAPI and packaged inside the Tauri
desktop app) while preserving the strict thin-client boundary.

**Key architectural choices:**

1. **Global portal-mounted approval banner in `app/layout.tsx` (`GlobalApprovalBanner.tsx`).**
   - *Alternatives:* leaving approval cards solely on `/autopilot` or inside
     `/workbench`.
   - *Why:* gated GPU launches, host shell commands, file writes, MCP writes,
     and hybrid escalations auto-deny if unanswered. Polling `/approvals/pending`
     via `usePolling` in the top navigation bar (and opening a `ModalPortal`
     drawer on `<body>` with preview/diff + 1-click Approve/Deny) guarantees
     pending requests are visible and actionable from every page without ever
     being clipped by card `overflow-hidden` or `backdrop-filter` containers.

2. **Two dedicated destinations (`/models` Model Hub and `/workbench` 3-Pane Agent Workbench) plus focused upgrades to existing views.**
   - *Why:* keeps the existing Fleet (`/`), Jobs (`/jobs`), Storage (`/storage`),
     Autopilot (`/autopilot`), Activity (`/history`), and Settings (`/settings`)
     pages clean and backwards-compatible while giving models/engines/runners/
     deploy-wizard/client-configs a unified home at `/models` and interactive
     multi-turn coding/research sessions (live SSE with `AbortController`
     cleanup, tool/diff cards, checkpoints/rollback, recursive Swarm Topology,
     hybrid escalation, Shootouts & Capsules) a full 3-pane cockpit at
     `/workbench`.

3. **Zero client-side business logic, zero raw `setInterval`, static-export query handling, and headless Chromium E2E verification.**
   - *Why:* all VRAM sizing, candidate ranking, pricing, spend totals, and
     redaction/capsule hashing come exclusively from backend responses; missing
     metrics render `—` rather than invented zeros. All periodic reads use
     `usePolling` (in-flight guarded, pauses when hidden), URL query params are
     read client-side inside `useEffect` (never un-wrapped `useSearchParams`),
     and `dashboard/e2e/harness-workbench.mjs` + `dashboard/e2e/modal-portal.mjs`
     verify the real static export served same-origin by a `MANIFOLD_MOCK=1`
     backend in headless Chromium (zero live spend).


## 2026-12-16 - Live Field-Hardening Pass (Apple Silicon Metal + Lambda H100 PCIe)

First real-hardware end-to-end validation of Phases 114–124 (live Apple Silicon
`llama-server` serving `Qwen2.5-Coder-3B-Instruct-GGUF` + live Lambda
`gpu_1x_h100_pcie` serving `Qwen2.5-Coder-7B-Instruct` with real Claude Code
CLI, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `manifold-agent`,
remote GPU harness, hybrid Apple-Silicon → H100 escalation, capsules,
distillation export, and rescue-first teardown).

**Fixes driven by real hardware:**

1. **Lossless KV cache (`auto`) when VRAM has headroom; step down to `fp8` only when tight or requested (`model_compiler.py`).**
   - *Observed live on H100:* compiling `--kv-cache-dtype fp8` unconditionally for
     `target >= 32768` on Hopper degraded long-context (~16K) generation quality
     on `Qwen2.5-Coder-7B-Instruct` (token repetition/truncation in Claude Code
     and harness turns) even while 50+ GB of HBM3 sat unused.
   - *Decided:* start at `auto` unless `quant_preference="fp8"`, and let the
     existing tight/overflow step-down switch to `fp8` on Hopper/Ada/Blackwell
     when native precision does not comfortably fit.

2. **Turing & Volta GPUs (`gpu_1x_rtx6000`, T4, V100) emit `--dtype half` (`model_compiler.py`).**
   - *Why:* modern HF checkpoints declare `torch_dtype: bfloat16`, which crashes
     vLLM/SGLang on compute capability < 8.0 unless `--dtype half` is supplied.

3. **Manifold-managed local runners auto-routed on `/v1/models` + accurate llama.cpp per-slot context (`gateway_router.py`, `local_runners.py`, `brains.py`, `harness/runtime.py`).**
   - *Why:* runners explicitly started via `POST /local-runners/start` are
     Manifold-owned endpoints and should appear immediately on `/v1/models`
     without requiring `include_local_engines` (which remains opt-in for
     unmanaged Ollama/LM Studio). Defaulting `parallel=1` and reporting
     `ctx_size // parallel` + reading `meta.n_ctx` in `HarnessRuntime._server_window`
     keeps Context % gauges and compaction thresholds truthful. Lookup of
     `observed_tok_per_sec` now keys on `brain.ref` as well as bare model name.

4. **Echoed `<harness_status>` stripping + Dashboard API contract fixes (`runtime.py`, `prompts.py`, `dashboard/lib/api.ts`, `models/page.tsx`, `workbench/page.tsx`, `ShootoutCapsulesPanel.tsx`).**
   - *Why:* small local models echoed `<harness_status>` into replies and
     exported distillation JSONL; stripping leading echoed blocks fixes both.
     Fixed `DeployModelWizard` candidate region/filesystem pickers and
     `regions_with_capacity`/`blocked` mapping, unwrapped `forkHarnessSession`
     (`{ session }`) and `agentCapsule` (bare object), exposed `SwarmNode`
     `estimated_cost_usd`/`tokens_used`, and auto-ensured `.jsonl` on dataset
     export.

## 2026-11-24 — Phase 113: an Intel Mac gets its own dmg

**What.** The desktop workflow builds a second macOS dmg on the
`macos-15-intel` runner (`Manifold_<ver>_x64.dmg`), and the Apple Silicon row
moves from `macos-14` (GitHub announced its retirement on 2026-10-01) to `macos-15`. The
release job now names each installer it requires (`*_aarch64.dmg`,
`*_x64.dmg`, `*.msi`) instead of counting files.

**Alternatives.** (1) A universal binary: Tauri can lipo the Rust shell, but
the PyInstaller onedir backend freezes for the host arch only, so "universal"
would mean freezing twice and merging ~100MB of `_internal/` per-file - a
fragile build for one user. (2) Cross-building x64 on the arm64 runner under
Rosetta: possible, but the dmg handshake test would then run translated, not
native, and prove less. (3) A runner-label count of 3: passes with two arm64
dmgs and no Intel one, which is the exact failure this phase exists to catch.

**Why.** Separate native builds are the same pipeline twice, each proven by
the same mount-and-handshake step on its own arch. Shelf life: GitHub
supports x86_64 macOS images until about Aug 2027; after that this row needs
a self-hosted Intel runner or a local build.

## 2026-12-20 - v0.3.1: the harness front ends read the fields the backend sends

**What.** v0.3.0 was tagged and never released: the desktop workflow's
`macos-14` runner had been retired, the macOS build died in one second and
the release job was skipped. Phase 113 (the entry above, written on
2026-11-24 and merged only now) already moved the build to `macos-15` and
added the Intel dmg, so merging it is the release fix. The rest of this
entry is what a live run of the harness found before the retag: an isolated
real-mode backend, a scripted local model on 127.0.0.1:11434, `manifold-agent`
and the Workbench driven against it. Every item passed the existing tests.

1. **`manifold-agent` printed the first few words of each reply.** The
   event hub deletes a turn's delta rows as soon as the turn is saved
   (`events.py`, `end_turn`), so a reader that is a moment behind never
   receives the last deltas. The CLI printed the saved reply only when it
   had streamed nothing. Now it prints whatever part of the saved reply the
   deltas did not show (`unshown_reply_text`).
2. **The approval prompt showed a cut JSON blob, and tool lines showed no
   arguments.** A harness card keeps what will run under `args.preview`, and
   `tool_started` carries the call under `arguments`. The CLI, the Workbench
   bar and the global approvals drawer all looked for `args.command`. They
   now read the preview (`describe_approval` in the CLI,
   `dashboard/lib/approvalCard.ts` for both dashboard surfaces) and show the
   command, where it runs, the sandbox, the risk and the diff.
3. **"No ready model" for a backend that was down or a token that was
   refused.** `pick_default_model` swallowed every error. It now raises a
   connection failure, a 401 and a 403 as they are.
4. **The CLI read `MANIFOLD_DATA_ROOT`; the backend reads
   `MANIFOLD_DATA_DIR`.** One name now.
5. **`/cost` and the Workbench read `total_input_tokens` and
   `total_output_tokens`, which the backend has never sent.** Both show
   `tokens_used`. `/cost` also asked `GET /spend`, which is not a route; it
   asks `/spend/summary`.
6. **A resumed session that was waiting for approval went straight to the
   prompt.** The headless run's own message says to resume interactively.
   The REPL now shows the pending card first.
7. **A local model looked like no model.** With Ollama answering and
   nothing on a GPU, a request for any other name was told to "start a
   vllm-serve job", and the doctor said "0 model(s) ready". The refusal now
   names the local refs that answer, and the doctor lists them.

**Alternatives.**

- *Keep delta rows until every reader has caught up* instead of item 1.
  The hub does not know its readers (SSE, long-poll, MCP, a client that
  never comes back), and the design already says the turn row is the whole
  text and the deltas are a preview. The client reconciles, as the
  Workbench does.
- *List local engines on `/v1/models` by default* instead of item 7. That
  listing is opt-in (`include_local_engines`, docs/openai-proxy.md) and the
  lenient "only model there is" rule is for instance-served models. Both
  are standing decisions, and neither changes here: only the words of the
  refusal and of the doctor row do. The local refs are read on the refusal
  path alone, so a request that routes never waits on a local engine.
- *Show tokens in and out.* The session keeps one total (prompt plus
  completion of every call, `tokens_used`, with `tokens_estimated` when a
  call reported no usage). Splitting it in the client would mean summing
  turn usage that compaction and estimates make incomplete. One truthful
  total beats two invented ones.
- *Show a context percentage of the assumed window.* When the model server
  reports no window the view sends `percent: null` on purpose. The CLI and
  the Workbench show the token count and say that the window is assumed;
  they do not compute a percentage the backend declined to give.
- *Search every known folder for the token even when `MANIFOLD_DATA_DIR`
  is set.* The variable says where this backend's `.env` is. A token found
  in another installation's `.env` belongs to a different backend, and
  sending it to this one is at best a 401. Set, it is the only folder read.

**Why these and no more.** Each is a client reading a field the backend
does not send, or passing over a refusal the backend worded well. None
changes a guard, a route's contract or a default. Also decided: the
default model is never a `cli:` brain (the harness cannot run on one) or an
`api:` one (a paid API is never chosen for the user), in the CLI and in the
Workbench's quick-pick. A harness card counts down to its own
`args.expires_at`; the harness and Autopilot timeouts are separate
settings, and the drawer used Autopilot's for both.

**Not done here.** A session-scoped "always allow this exact command", a
guard for a model repeating one failing call, and a way to see or set
`harness.local_roots` without editing `config.yaml`. All three change the
approval or admin model and wait for the owner. The Workbench E2E still
does not run a session.

## 2026-12-21 - Phase 126: allow one exact command for the rest of a session

**Decided (owner, 2026-12-21).** Amends owner decision 1 of Phase 119
("without Docker, every command that is not plainly read-only asks first").
The person approving a shell card may choose "Allow for session" instead of
"Approve": the same command text, in the same folder and sandbox, then runs
in that session without a new card until someone revokes it. Everything else
about the floor stands. No setting turns it off, no default changes, and
`gated_classes` still cannot express an exception.

**The cost, plainly.** An allow fixes the command's text, not what it does.
`pytest -q` runs whatever the project's files say, and the agent edits those
files. On this machine without Docker, an allowed test command is therefore
a way to run any code with the owner's rights and no card. A host card lists
the files the session changed so that a person can look before each run, and
an allow gives that look up. This is what the feature is, not a gap in it: an
edit and test loop IS "the files changed, run it again", so asking again
after an edit would remove it. The sentence is printed beside the choice in
the Workbench, the drawer and the CLI, not left to the guide.

**How it is kept narrow, and why.**

- *Exact text.* No pattern, prefix or tidying of spaces. `pytest *` would
  let the model choose the arguments, and arguments load code
  (`-p plugin`, `--rootdir`).
- *`build_test` and `mutating` only.* A command classified `network` or
  `destructive`, a file write, GPU spend, an MCP call and a rollback are
  decided one at a time, always. The match re-checks this, so a row alone
  can never widen it.
- *Not when the card changed the text to show it* (`preview_notes`). The
  comparison is on the exact text, and the person would be allowing text
  they did not read.
- *Granting needs control of the session* (its creator or an admin; admin
  only for a local one), the same as revoking. Any operator may still
  approve another operator's card once. Without this an operator could give
  a standing permission in a session they cannot revoke it in.
- *It lapses with the key that gave it.* Read at every use, as
  `principal_problem` does for the session's creator. A lapsed allow is not
  listed either, because the list says what runs without asking.
- *Never carried over.* A fork and a subagent are sessions of their own.
- *Never silent.* Each run that skipped a card publishes `approval_skipped`,
  writes an audit row, is marked `session_allow` on its tool turn, and shows
  in the Workbench and the CLI. The audit rows name the allow's id and never
  the command: viewers read the log, and a local session's commands are
  admin-only.
- *After everything a card came after.* The access check, the classifier,
  the operand jail and the step's checkpoint all still run first. Only the
  question is skipped.

**Alternatives.**

- *A list of allowed commands in config.yaml.* It would outlive the session
  and the person's attention, and it is configuration removing a floor.
- *Free every `build_test` command on the host.* The model picks the
  command, so this frees arbitrary code without anyone having seen it once.
- *Allow until a file changes.* See above: it asks after every edit.
- *Keep allows in memory.* A restart would then change what asks without a
  word. A row can be listed, revoked and audited.
- *Let the MCP `decide_approval` tool grant one.* Left out on purpose: the
  bridge is how agents reach Manifold, and a standing permission is a
  person's to give. (The HTTP route cannot tell a person from a program
  holding their token, and does not pretend to.)

Where Docker is usable it is still the better answer: build and test
commands run free there, in a container that sees only the workspace and has
no network, and this feature is not needed.

**Also changed.** The approvals drawer and the Workbench treated every 4xx
answer to a decision as "already decided" and said nothing. Only 409 means
that. A refusal (a role, a card that cannot be allowed) now shows the
backend's sentence and says the action is still pending.

**Not done here.** The Autopilot page's older approvals panel has no "Allow
for session" button; approving a harness card there approves it once.
