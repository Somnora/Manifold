# Team mode: one Manifold, several people

One machine runs the backend; teammates reach it over the network with
their own named tokens. The guards, the audit trail, and the spend ledger
are shared, which is the point: one place where the money is visible and
one set of rules it obeys.

## The two walls

The backend refuses to serve a network it is not ready for, judged on
every request by the interface the connection actually arrived on:

1. **No token, no network.** Requests arriving on a non-loopback
   interface are refused (403) while no `MANIFOLD_API_TOKEN` is
   configured. A launch console must never be an open LAN service.
2. **No plaintext tokens on the wire.** With a token configured,
   non-loopback plain-HTTP requests are refused unless
   `server.allow_plaintext_lan: true` in `config.yaml`. Set that ONLY
   when the wire is already encrypted below HTTP; a Tailscale/WireGuard
   tailnet is the canonical case. TLS needs no opt-in.

Local requests on 127.0.0.1 are never affected by either wall.

The installed app listens on its own computer only. Team mode runs the
backend from a checkout of the repo, which serves the dashboard too once its
pages are built:

```bash
cd dashboard && npm install && npm run build
```

## Recommended: serve over Tailscale

The backend host joins your tailnet, and the wire is encrypted end to end
without certificates:

```bash
# on the backend machine, from backend/
uv run uvicorn app.main:create_default_app --factory --host 0.0.0.0
# config.yaml: server.allow_plaintext_lan: true  (the tailnet IS the TLS)
```

Teammates open `http://<tailscale-ip>:8000`, paste their token once, and
the dashboard is theirs. Prefer binding to the tailscale interface's own
IP over `0.0.0.0` when the machine also sits on an untrusted LAN.

## Alternative: TLS directly

```bash
uv run uvicorn app.main:create_default_app --factory \
    --host 0.0.0.0 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

No config opt-in needed; the plaintext wall only watches `http`.

## Tokens: one per person, one per agent

In Settings, under Limits & team, "API access" makes a token per
teammate and per agent, each with a role and, where it makes sense, an
hourly ceiling:

- **role** - `viewer` observes (spend, instances, logs; launches
  nothing), `operator` works (launches, jobs, terminals, files),
  `admin` governs (secrets, policy, credentials). Admin tokens can only
  be minted by the owner token (the one in `.env`).
- **What a viewer does not read** - keys. Where a command or a log holds
  one, a viewer sees `[REDACTED]`. Manifold finds the usual forms: its own
  keys, those of Hugging Face, OpenAI, GitHub and others, and what follows a
  name like `PASSWORD=`. A secret of another form stays, so keep secrets in a
  `.env` on the filesystem and not in a command.
- **$/hr cap** - an ENFORCED ceiling on that principal's attributed
  hourly burn. A launch that would cross it is refused with the numbers
  in the message. Jobs and capacity watches count against whoever
  created them, so an auto-managed job cannot outspend its author.

Every launch, job, and audit row carries the principal's name, and the
Activity page's "Where it went" groups spend **by who** caused it.

## What stays local-only

- **The terminal behind the `>_` button** is a shell on the backend's
  computer, as the user the backend runs as, so it can read the `.env`. It
  opens only on that computer: a token from elsewhere is refused, an admin's
  too. `hub.local_terminal: false` in `config.yaml` switches it off there as
  well.
- **Agent sessions in a folder of that computer** are for admins, and only
  someone who is at it can add a folder (docs/agent-harness.md).
- **Settings that write secrets** (`.env` writers) are admin-only, and no
  route returns what is in the `.env`.
- **Mock mode** stays a zero-credential local demo; the no-token wall
  applies to it too, so a demo backend does not serve the LAN.

What an operator does reach there: **the command-line models** (`cli:claude`,
`cli:codex`, `cli:gemini`), when those programs are installed on the
backend's computer. They run under the login of whoever set them up, and a
prompt can ask them to read files. If your operators should not have that,
write `hub: {cli_brains: []}` into `config.yaml`.

## The policy file: guardrails you review like code

`policy.yaml` (next to `config.yaml` in the data dir) constrains WHICH
launches are possible - instance-type and region allowlists, a
per-instance rate cap, a required max lifetime, and whether a model server
may run code from the model's repo - globally and per role,
binding every principal **including the owner**. Role blocks tighten the
global block; they can never widen it. The
[`policy.yaml` of the repository](../policy.yaml) explains every rule and can
be copied.

It is deliberately not editable from the dashboard: the file loads at
boot, `GET /policy` (and the Settings page) shows exactly what is
enforced, and changing it means editing the file and restarting - so in
a team repo, every guardrail change is a reviewed commit with an author.

Missing file = every launch is allowed, and code from a model's repo is
refused. Invalid file = the backend **refuses to
start**, unknown keys included: a typo that silently constrained nothing
would be a hole shaped exactly like a guard.

## The database stays SQLite (a decision, not a default)

Team mode is one shared backend process, not N backends sharing a
database. Behind one process, SQLite in WAL mode handles a small team's
write rate with room to spare, and every guard runs in-process where a
transaction is a function call. The `Database`/`TaskQueue` interfaces
are the swap point if a future phase genuinely needs a network database;
what would force that is multiple backend REPLICAS, which would also
need distributed guard state - a different product. See DECISIONS.md.
