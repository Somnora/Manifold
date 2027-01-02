"""SQLite persistence for orchestrator metadata.

One table per concern; jobs and benchmarks tables arrive with Phase 4.
Uses the stdlib sqlite3 driver guarded by a lock — this is a single-user
local tool and every statement here runs in well under a millisecond.
(See DECISIONS.md: "Plain sqlite3 instead of an async driver".)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import audit_words
from .machine_names import next_name
from .redact import without_known_keys

# What this database, and the JSON every answer is written in, can hold.
# - SQLite stores integers as signed 64 bits; a larger one fails the
#   statement with OverflowError.
# - SQLite stores NaN as NULL, which most columns here read as "not set"
#   (for a ceiling: no ceiling). JSON cannot write NaN or Infinity at all.
# - Text is stored as UTF-8, which has no encoding for a lone surrogate
#   (half of a surrogate pair; JSON can carry one as an escape such as
#   "\ud83d").
# So a value from outside (a request, a tool argument, a config value) is
# checked with one of the three functions below before it is used, stored
# or echoed. They share one walk, so they cannot drift apart.
SQLITE_MAX_INTEGER = 2 ** 63 - 1
SQLITE_MIN_INTEGER = -(2 ** 63)

NOT_FINITE = "a number that is not finite (NaN or Infinity)"
NOT_64_BIT = "an integer outside the 64-bit range the database stores"
# Worded so that "the request contains " + LONE_SURROGATE is the sentence
# the task routes have always refused such text with
# (run_capsules.UNSTORABLE_TEXT); a test holds the two together.
LONE_SURROGATE = ("text that cannot be stored as UTF-8 (a lone surrogate "
                  "character)")


def _first_unstorable(value: Any, *, integers: bool, text: bool) -> str | None:
    """Why `value` cannot be held, or None. Looks inside dicts (keys and
    values), lists and tuples at any depth.

    A loop over a stack rather than recursion, so a deeply nested value
    cannot exhaust the interpreter's stack. bool is an int in Python and
    is always fine."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, bool):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                return NOT_FINITE
        elif isinstance(item, int):
            if integers and not SQLITE_MIN_INTEGER <= item <= SQLITE_MAX_INTEGER:
                return NOT_64_BIT
        elif isinstance(item, str):
            if text:
                try:
                    item.encode("utf-8")
                except UnicodeEncodeError:
                    return LONE_SURROGATE
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return None


def not_finite(value: Any) -> str | None:
    """NOT_FINITE when `value` holds NaN or Infinity at any depth, else
    None. For JSON that is only passed on (the /v1 gateway relays a body
    to a model server): no JSON writer can send such a number, but an
    integer of any size and any text travel fine."""
    return _first_unstorable(value, integers=False, text=False)


def unstorable_json(value: Any) -> str | None:
    """Why `value` cannot be kept as JSON text, or None: a number that is
    not finite, or text with no UTF-8 encoding, at any depth. For
    free-form JSON that is stored as text (task parameters, preferences,
    audit arguments). An integer of any size fits in JSON text."""
    return _first_unstorable(value, integers=False, text=True)


def unstorable_number(value: Any) -> str | None:
    """Why a number bound for a database column cannot be held, or None:
    not finite, or an integer past the 64 bits SQLite stores."""
    return _first_unstorable(value, integers=True, text=False)


# Launch rows in any of these states may have a REAL instance attached (or
# about to attach). Everything else is settled history.
logger = logging.getLogger("manifold.db")

LIVE_LAUNCH_STATUSES = ("launching", "retrying", "booting", "active")


def open_read_only(db_path: Path | str) -> sqlite3.Connection:
    """The database at `db_path`, for looking only. sqlite wants an address
    for that, and in one of those `#`, `?` and `%` mean something: written as
    they are, a folder named `a#b` had it open, and make, a file named `a`."""
    address = quote(os.fsencode(db_path))
    return sqlite3.connect(f"file:{address}?mode=ro", uri=True)


def live_launches(db_path: str) -> list[dict]:
    """Launches in the database at `db_path` that may still have a real
    instance behind them. Read-only and tolerant of a missing file or
    table: used by the mock-mode startup guard, which must be able to
    inspect the REAL database without opening it for writing."""
    try:
        conn = open_read_only(db_path)
    except sqlite3.OperationalError:
        return []          # no database yet: nothing live
    try:
        conn.row_factory = sqlite3.Row
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        rows = conn.execute(
            f"SELECT id, requested_type, region, status FROM launches "
            f"WHERE status IN ({marks})",
            LIVE_LAUNCH_STATUSES,
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []          # schema not created yet
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS launches (
    id                  TEXT PRIMARY KEY,
    provider            TEXT NOT NULL DEFAULT 'lambda',
    created_at          TEXT NOT NULL,          -- ISO 8601 UTC
    requested_type      TEXT NOT NULL,          -- what the user asked for
    launched_type       TEXT,                   -- what actually launched (may be a fallback)
    region              TEXT NOT NULL,
    filesystem          TEXT,
    connection_mode     TEXT NOT NULL,
    hourly_rate_cents   INTEGER,
    status              TEXT NOT NULL,          -- launching|retrying|booting|failed|active|terminated
    attempts            INTEGER NOT NULL DEFAULT 0,
    error               TEXT,                   -- last error message, for the dashboard
    lambda_instance_id  TEXT,
    -- When Lambda ACCEPTED the launch. NOT when billing starts: Lambda bills
    -- from the moment the instance passes health checks, which is later. So
    -- this is a deliberate UPPER BOUND on billing start (see spend.py).
    launched_at         TEXT,
    active_at           TEXT,                   -- when the instance reached "active"
    terminated_at       TEXT,                   -- a stop we OBSERVED
    -- The last sweep that saw this instance alive on the cloud, and the sweep
    -- that concluded it was gone without observing the stop. Together they
    -- bound the cost of a launch nobody watched die (spend.py "unresolved").
    -- resolved_at is never a substitute for terminated_at: inferring a stop
    -- time and writing it there would turn a visible unknown into a lie.
    last_seen_at        TEXT,
    resolved_at         TEXT,
    keep_alive          INTEGER NOT NULL DEFAULT 0,  -- idle auto-termination switched off
    idle_timeout_seconds REAL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,
    actor       TEXT NOT NULL,      -- a principal name, or "backend"/"autopilot"
    action      TEXT NOT NULL,
    detail      TEXT
);

-- Phase 79: named API principals. The row holds a HASH of the token, never
-- the token: the value is shown exactly once at mint time and cannot be
-- recovered from this table (secrets stay in .env / in the caller's hands,
-- the database stores only enough to recognize one). Revoked rows are kept,
-- not deleted - created_by columns elsewhere point at these names, and
-- attribution history must survive the credential it came from.
CREATE TABLE IF NOT EXISTS api_principals (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    token_hash   TEXT NOT NULL UNIQUE,  -- sha256 hex of the token value
    created_at   TEXT NOT NULL,
    created_by   TEXT NOT NULL,          -- which principal minted this one
    last_used_at TEXT,
    revoked_at   TEXT
);

CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    template        TEXT NOT NULL,
    parameters      TEXT NOT NULL,      -- JSON of user-supplied values
    status          TEXT NOT NULL,      -- queued|running|succeeded|failed|skipped
    instance_id     TEXT,               -- where it ran
    started_at      TEXT,
    finished_at     TEXT,
    exit_code       INTEGER,
    error           TEXT,               -- dispatcher-level error, if any
    output_paths    TEXT,               -- JSON list of persistent paths
    -- Auto-manage (Phase 24): a job that owns its own instance lifecycle.
    -- When auto_manage=1 the dispatcher launches a dedicated instance for
    -- this job (gpu_type/region/filesystem), runs it, syncs, and terminates.
    auto_manage     INTEGER NOT NULL DEFAULT 0,
    gpu_type        TEXT,               -- requested instance type (auto-manage)
    region          TEXT,
    filesystem      TEXT,
    launch_id       TEXT,               -- the launch this job's lifecycle created
    lifecycle       TEXT,               -- queued|waiting|launching|ready|running|
                                        -- syncing|terminating|done|failed|cancelled
    lifecycle_detail TEXT,              -- human "why" for the current state
    lifecycle_events TEXT,              -- JSON {state: iso-ts}, one stamp per state
    capsule_id      TEXT                -- immutable execution record; NULL on legacy rows
);

CREATE TABLE IF NOT EXISTS task_logs (
    task_id     TEXT NOT NULL,
    seq         INTEGER NOT NULL,       -- ordering within a task
    at          TEXT NOT NULL,
    line        TEXT NOT NULL,
    box_line    INTEGER,                -- whole lines of the box's own log up to here
    PRIMARY KEY (task_id, seq)
);

CREATE TABLE IF NOT EXISTS task_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id             TEXT NOT NULL,
    at                  TEXT NOT NULL,
    kind                TEXT NOT NULL,
    detail              TEXT,
    instance_id         TEXT,
    cost_cents_at_event INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_task_events_task_id
    ON task_events(task_id);

-- A capsule has two append-only halves.  The submission snapshot is written
-- in the same transaction as its task; the terminal result is inserted once
-- after settlement.  Neither table has an UPDATE path, and neither is cleared
-- with mutable task history.
CREATE TABLE IF NOT EXISTS run_capsules (
    id                  TEXT PRIMARY KEY,
    task_id             TEXT NOT NULL UNIQUE,
    parent_capsule_id   TEXT,
    created_at          TEXT NOT NULL,
    template_name       TEXT NOT NULL,
    template_sha256     TEXT NOT NULL,
    snapshot_json       TEXT NOT NULL,
    capsule_sha256      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_run_capsules_created_at
    ON run_capsules(created_at DESC);

CREATE TABLE IF NOT EXISTS run_capsule_results (
    capsule_id          TEXT PRIMARY KEY,
    recorded_at         TEXT NOT NULL,
    status              TEXT NOT NULL,
    result_json         TEXT NOT NULL,
    result_sha256       TEXT NOT NULL
);

-- What the capsule LIST shows about a settled run: when it was recorded,
-- its status, its runtime and its cost, copied out of the result in the
-- same transaction that writes it.  result_json embeds the run's whole
-- log, so a list that read it paid for megabytes per row on every 5 s
-- poll.  The list reads this table and never opens run_capsule_results.
-- This copy is NOT covered by result_sha256: the detail view, which loads
-- the record anyway, verifies the record and says whether this copy still
-- agrees with it (summary_matches_result).  Append-only like its two
-- neighbours: one INSERT per result, no UPDATE path.
CREATE TABLE IF NOT EXISTS run_capsule_result_summaries (
    capsule_id          TEXT PRIMARY KEY,
    recorded_at         TEXT NOT NULL,
    status              TEXT NOT NULL,
    runtime_seconds     REAL,            -- NULL = not known at settlement
    actual_cost_cents   INTEGER          -- NULL = not known at settlement
);


CREATE TABLE IF NOT EXISTS clusters (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    status              TEXT NOT NULL,   -- provisioning|active|degraded|failed|terminated
    gpu_type            TEXT NOT NULL,
    region              TEXT NOT NULL,
    filesystem          TEXT NOT NULL,
    node_count          INTEGER NOT NULL,
    head_instance_id    TEXT,
    head_ip             TEXT,
    cost_cents          INTEGER NOT NULL DEFAULT 0,
    terminated_at       TEXT
);

CREATE TABLE IF NOT EXISTS cluster_nodes (
    cluster_id          TEXT NOT NULL,
    instance_id         TEXT NOT NULL,
    role                TEXT NOT NULL,   -- head|worker
    node_index          INTEGER NOT NULL,
    ip                  TEXT,
    -- The node's own status since Phase 118 (node_status_from_launch):
    -- booting|provisioning|active|failed|terminated. A row from before
    -- Phase 118 whose launch row is missing keeps what it was written with.
    status              TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    PRIMARY KEY (cluster_id, instance_id)
);
CREATE INDEX IF NOT EXISTS idx_cluster_nodes_cluster_id
    ON cluster_nodes(cluster_id);


CREATE TABLE IF NOT EXISTS agent_runs (
    id                  TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    goal                TEXT NOT NULL,
    brain_instance_id   TEXT NOT NULL,   -- instance serving the model
    brain_model         TEXT,            -- model id driving the run
    status              TEXT NOT NULL,   -- running|succeeded|failed|cancelled|exhausted
    max_steps           INTEGER NOT NULL,
    steps_taken         INTEGER NOT NULL DEFAULT 0,
    summary             TEXT,            -- the agent's own closing summary
    error               TEXT,
    finished_at         TEXT,
    resumed_at          TEXT,            -- when it last went on (Phase 585)
    doing               TEXT             -- JSON {seq, at, thought, action, args} of the
                                         -- action under way; a step once it has ended
);

CREATE TABLE IF NOT EXISTS agent_steps (
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    at          TEXT NOT NULL,
    thought     TEXT,
    action      TEXT NOT NULL,
    args        TEXT NOT NULL,           -- JSON
    result      TEXT NOT NULL,           -- JSON observation fed back
    PRIMARY KEY (run_id, seq)
);

-- Human approval gates for autopilot actions (Phase 36): a run with
-- require_approval pauses spend/destructive actions here until decided.
CREATE TABLE IF NOT EXISTS approvals (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    action      TEXT NOT NULL,
    args        TEXT NOT NULL,          -- JSON
    status      TEXT NOT NULL,          -- pending|approved|denied|expired
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);

-- Notifications (Phase 37): the ping an unattended run owes you. One row
-- per event; the dashboard polls unread ones and raises a toast + an OS
-- notification. Kinds are toggled individually in Settings.
CREATE TABLE IF NOT EXISTS notifications (
    id          TEXT PRIMARY KEY,
    at          TEXT NOT NULL,
    kind        TEXT NOT NULL,          -- see preferences.NOTIFICATION_KINDS
    title       TEXT NOT NULL,
    body        TEXT NOT NULL DEFAULT '',
    ref         TEXT,                   -- task/approval/run/instance id
    -- The folder on a filesystem that it tells of, "/lambda/nfs/<fs>/..." (652).
    files       TEXT,
    read        INTEGER NOT NULL DEFAULT 0,
    -- Taken out of the bell by the user. The row stays without its text, so
    -- that what is said only once is not said again (Phase 427).
    cleared     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_notifications_unread
    ON notifications(read, at);

-- User preferences (Phase 37): approval policy, notification toggles, and
-- the data-safety policy, as one JSON blob. config.yaml holds the DEFAULTS;
-- this holds what the user changed in Settings (a UI must not rewrite a
-- commented YAML file). See preferences.py.
-- Requests that carried a name of their own, and what they were answered
-- (once.py, Phase 426). No answer: it never got to its end. Kept for a day.
CREATE TABLE IF NOT EXISTS asked_once (
    name   TEXT PRIMARY KEY,            -- a hash of caller, address and name
    at     TEXT NOT NULL,
    status INTEGER,
    answer TEXT
);

CREATE TABLE IF NOT EXISTS preferences (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL           -- JSON
);

-- User-chosen display names for instances (Phase 39). Lambda fixes an
-- instance's name at launch; this is Manifold's own overlay, applied
-- wherever instances are shown. Deleting the row restores Lambda's name.
CREATE TABLE IF NOT EXISTS instance_names (
    instance_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL
);

-- What each cloud calls its machine types ("1x A10 (24 GB PCIe)"), as last read
-- from its catalog (Phase 561). For showing only: a launch reads the catalog.
CREATE TABLE IF NOT EXISTS machine_types (
    provider    TEXT NOT NULL,
    name        TEXT NOT NULL,
    description TEXT NOT NULL,
    PRIMARY KEY (provider, name)
);

-- The Autopilot project brief: ONE persistent description of what the user
-- is working on overall, included in every run's system prompt so a goal
-- reads as a step in the project instead of an isolated command.
-- updated_by / updated_by_role: who wrote it, and their role when they did
-- (Phase 119 review round 25). Any operator may write the brief, and the
-- agent harness puts it in a session's system prompt, so a session only an
-- admin may create takes it only from an admin. NULL = not recorded (a row
-- from before these columns): nobody can say who wrote it.
-- writer_content_sha256: the sha256 of the text that writer stored. The
-- writer is believed only for exactly that text. A build from before
-- these columns, pointed at the same database, replaces content and
-- updated_at and leaves the rest: without this, its text would pass as
-- written by whoever wrote the brief before it.
CREATE TABLE IF NOT EXISTS project_brief (
    id                    INTEGER PRIMARY KEY CHECK (id = 1),
    content               TEXT NOT NULL DEFAULT '',
    updated_at            TEXT,
    updated_by            TEXT,
    updated_by_role       TEXT,
    writer_content_sha256 TEXT
);

-- Phase 99: hand-started model servers, adopted. A server the templates
-- cannot express (or that predates them) gets registered here and becomes
-- a first-class citizen of the OpenAI proxy: routed at localhost:8000/v1,
-- its traffic counted as activity. The port is a LOOPBACK port on the
-- instance, reached only over the managed SSH connection - the
-- nothing-listens-on-the-network rule is untouched.
CREATE TABLE IF NOT EXISTS registered_endpoints (
    instance_id  TEXT NOT NULL,
    port         INTEGER NOT NULL,
    model_id     TEXT NOT NULL,
    note         TEXT,
    created_by   TEXT,
    created_at   TEXT NOT NULL,
    PRIMARY KEY (instance_id, port)
);

-- A directory on an instance's SCRATCH disk that a template declared a
-- re-downloadable cache, written when a task is dispatched there with no
-- filesystem (storage_mode 'ephemeral_cache'). The termination rescue reads
-- it to tell a model cache from data it must save.
-- Keyed by the INSTANCE on purpose, not read off the task's row: job
-- history is the user's to clear, and when the declaration lived only on
-- the task, clearing a stopped server's row made its box unreapable (the
-- weights counted as unsaved data again, with no filesystem to save them
-- to). The directory lives as long as the box does, so its row does too.
CREATE TABLE IF NOT EXISTS adopted_filesystems (
    instance_id  TEXT PRIMARY KEY,  -- one that Manifold did not launch
    filesystem   TEXT NOT NULL      -- as its cloud says; '': it has none
);

CREATE TABLE IF NOT EXISTS scratch_caches (
    instance_id  TEXT NOT NULL,
    path         TEXT NOT NULL,     -- absolute, under /workspace/ephemeral/cache/
    task_id      TEXT NOT NULL,     -- the first task that declared it
    declared_at  TEXT NOT NULL,
    PRIMARY KEY (instance_id, path)
);

-- Phase 100: research-key ANNOTATION only. The key VALUES live in
-- research-keys.env in the data dir and are never written to SQLite, a
-- log, or an audit row (see research_keys.py for the two-files/two-blast-
-- radii design). This table carries what a list view needs beyond
-- presence: who deposited a key, why, and when it was last handed out.
CREATE TABLE IF NOT EXISTS research_keys (
    name         TEXT PRIMARY KEY,
    note         TEXT,
    created_by   TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT,
    last_used_at TEXT,
    last_used_by TEXT
);

-- Phase 95: detached commands - long work started through Manifold that
-- outlives the request (and the backend: all live state is ON the box,
-- this row is the registry and the history). exit_code NULL with
-- exited_at set means VANISHED: it ended and how is not knowable - never
-- rendered as a normal exit.
CREATE TABLE IF NOT EXISTS detached_commands (
    handle       TEXT PRIMARY KEY,
    instance_id  TEXT NOT NULL,
    command      TEXT NOT NULL,
    note         TEXT,
    created_by   TEXT,
    started_at   TEXT NOT NULL,
    pid          INTEGER NOT NULL,
    exit_code    INTEGER,
    exited_at    TEXT,
    -- 0: a run_command that took longer than somebody waited for it (Phase
    -- 141). It is not evidence of work: a forgotten `tail -f` must not keep a
    -- paid box from its idle timeout for good.
    keeps_awake  INTEGER NOT NULL DEFAULT 1,
    -- Phase 411: what the end of its log says about why it failed. NULL: it did
    -- not fail, or nobody could read it. The log goes with the machine.
    reason       TEXT
);
CREATE INDEX IF NOT EXISTS idx_detached_instance
    ON detached_commands(instance_id);

-- Phase 112: GCP data volumes - MANIFOLD'S PRIVATE FACTS ONLY. The disk
-- itself lives at Google, and everything Google can answer (does it exist,
-- how big is it, who is it attached to) is asked of Google: a disk bills for
-- its provisioned size whether attached or not, so a SQLite-sourced list
-- would let a disk bill invisibly forever if this file were ever lost.
--
-- What only Manifold can answer is here. formatted_at is the load-bearing
-- one: NULL means Manifold has never issued mkfs against this disk, and it
-- is written BEFORE the mkfs command, never after. That ordering is what
-- makes a crash mid-format safe - the row says formatted, blkid comes back
-- blank, and volumes.plan_prepare refuses loudly instead of formatting a
-- disk twice. Because it transitions exactly once, a volume in that state
-- provably never held user data. fstype records WHAT was written, so a
-- later mount can verify it is looking at the disk it thinks it is.
CREATE TABLE IF NOT EXISTS volumes (
    name            TEXT PRIMARY KEY,
    zone            TEXT NOT NULL,
    size_gb         INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    formatted_at    TEXT,
    fstype          TEXT,
    used_bytes      INTEGER,    -- as a machine that had it last saw it
    used_at         TEXT
);

-- A volume that Google was asked for and that was not seen since: its answer was
-- lost, or Manifold was closed. A disk without a row in volumes is never mounted.
CREATE TABLE IF NOT EXISTS volumes_asked (
    name            TEXT PRIMARY KEY,
    zone            TEXT NOT NULL,
    size_gb         INTEGER NOT NULL,
    asked_at        TEXT NOT NULL
);

-- What the copies of ended machines (<filesystem>/ephemeral-backup/) took when
-- a machine that had the filesystem last ended. Only a running machine can
-- look, so this is kept, with its time (Phase 157).
CREATE TABLE IF NOT EXISTS saved_copies (
    filesystem      TEXT PRIMARY KEY,
    size_bytes      INTEGER NOT NULL,
    measured_at     TEXT NOT NULL
);

-- Terminations that are under way (Phase 581). A row goes when its termination
-- is over, so one that stands there at a start was cut short by the end of the
-- last backend.
CREATE TABLE IF NOT EXISTS endings (
    id              TEXT PRIMARY KEY,
    instance_id     TEXT NOT NULL,
    asked_at        TEXT NOT NULL,
    asked_by        TEXT,               -- NULL: the backend itself, which asks again when it still wants to
    choices         TEXT NOT NULL,      -- force, lose_home_files, save_here, reason, as JSON
    sent_at         TEXT                -- when its cloud was told; the answer may never have come
);

CREATE TABLE IF NOT EXISTS watches (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    instance_type   TEXT NOT NULL,
    region          TEXT NOT NULL,      -- "" = any region (Phase 556), read as None
    filesystem      TEXT,               -- needed only for auto-launch
    auto_launch     INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,      -- watching|available|launching|launched|failed|cancelled|unanswerable
    last_checked    TEXT,
    triggered_at    TEXT,               -- when capacity was first seen; on a watch that goes on after a lost launch, when that was
    launch_id       TEXT,               -- its launch, while and after it runs
    detail          TEXT,               -- why it was not launched, or goes on
    free_in         TEXT                -- where it was free, as a JSON list
);

-- Periodic GPU telemetry, sampled by the dispatcher while an instance is
-- connected. Backs the post-run utilization verdict, the right-size hint,
-- and idle-spend accounting. Purely advisory; nothing on the launch path
-- reads or writes this, and nothing destructive may be gated on it.
--
-- One row is one sample of the WHOLE BOX, not of one card:
--   vram_used_mib / util_pct  the MAX across the box's GPUs
--   util_pct_mean             the MEAN across the box's GPUs
--   gpu_count                 how many GPUs that sample covered
-- Every metric column is nullable on purpose. A GPU's driver may not
-- know a reading, and NULL ("this sample did not
-- say") must never be stored as 0 ("the GPUs were doing nothing").
CREATE TABLE IF NOT EXISTS telemetry_samples (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    instance_id     TEXT NOT NULL,
    at              TEXT NOT NULL,
    gpu_name        TEXT,
    vram_used_mib   INTEGER,
    vram_total_mib  INTEGER,
    util_pct        INTEGER,
    util_pct_mean   REAL,
    gpu_count       INTEGER
);
CREATE INDEX IF NOT EXISTS idx_telemetry_instance
    ON telemetry_samples(instance_id);
-- Additional composite for the time-windowed reads (spend/idle history):
-- the single-column index above still serves "everything for one instance",
-- this one keeps "one instance, one window" from scanning the whole table
-- as samples accumulate.
CREATE INDEX IF NOT EXISTS idx_telemetry_instance_at
    ON telemetry_samples(instance_id, at);

-- One row per request through the /v1 gateway (Phase 116). Every column
-- except the identity ones is NULL when the value was not measured: a
-- non-streamed request has no ttft_ms, a server that reported no usage
-- has no token counts, and tokens_per_sec exists only when it could be
-- computed from measurements. NULL is never written as 0.
CREATE TABLE IF NOT EXISTS proxy_requests (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id          TEXT NOT NULL,
    protocol            TEXT NOT NULL,      -- openai_chat | anthropic_messages
                                            -- | openai_responses | embeddings
    requested_model     TEXT NOT NULL,      -- what the client asked for
    resolved_model      TEXT,               -- what answered (NULL: not routed)
    instance_id         TEXT,               -- NULL for a local/API target
    principal           TEXT NOT NULL,
    status_code         INTEGER,
    prompt_tokens       INTEGER,
    cached_tokens       INTEGER,
    completion_tokens   INTEGER,
    ttft_ms             INTEGER,            -- streams only
    total_ms            INTEGER,
    tokens_per_sec      REAL,
    tool_calls_count    INTEGER,
    tool_repairs_count  INTEGER,
    stream              INTEGER NOT NULL DEFAULT 0,
    error               TEXT,               -- the gateway's own sentence;
                                            -- never a model server's text
    error_code          TEXT,               -- machine-readable, always safe
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proxy_requests_created
    ON proxy_requests(created_at);

-- Conversations behind POST /v1/responses' previous_response_id (Phase
-- 116): the chat messages up to and including one response. Short-lived
-- (expires_at) and readable only by the principal that created it.
CREATE TABLE IF NOT EXISTS gateway_responses (
    response_id TEXT PRIMARY KEY,
    principal   TEXT NOT NULL,
    model       TEXT NOT NULL,
    messages    TEXT NOT NULL,              -- JSON list of chat messages
    size_bytes  INTEGER NOT NULL DEFAULT 0, -- LENGTH(messages), kept beside
                                            -- it so the store's total is a
                                            -- sum of integers, not a read
                                            -- of every conversation
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gateway_responses_expires
    ON gateway_responses(expires_at);

-- Scale-from-zero model aliases (Phase 117, autowake.py). One row is both
-- the alias's CONFIGURATION (what an operator pinned; never defaulted at
-- wake time) and its STATE. The state lives here and not in memory so a
-- backend restart in the middle of a wake neither launches a second
-- machine nor forgets the first: every transition is a guarded UPDATE on
-- this row, and autowake's reconciler brings it back in line with the
-- launch and task it points at.
CREATE TABLE IF NOT EXISTS autowake_aliases (
    name                 TEXT PRIMARY KEY,
    -- configuration ---------------------------------------------------------
    model_id             TEXT NOT NULL,
    provider             TEXT NOT NULL,
    instance_type        TEXT NOT NULL,
    region               TEXT NOT NULL,
    filesystem           TEXT NOT NULL DEFAULT '',   -- '' = scratch only
    max_active_seconds   REAL NOT NULL,
    idle_timeout_seconds REAL NOT NULL,
    max_lifetime_seconds REAL,                       -- NULL = none set
    require_approval     INTEGER NOT NULL DEFAULT 0, -- can only ADD a gate
    options              TEXT NOT NULL DEFAULT '{}', -- JSON serving options
    created_by           TEXT NOT NULL,              -- whose limits a wake is judged under
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    -- state -----------------------------------------------------------------
    state                TEXT NOT NULL DEFAULT 'sleeping', -- sleeping|waking|awake
    wake_id              TEXT,      -- one per wake; also tags the launch's purpose
    wake_started_at      TEXT,
    woken_by             TEXT,      -- the principal whose request started it
    approval_id          TEXT,      -- set while the wake waits on a human
    launch_id            TEXT,
    task_id              TEXT,
    instance_id          TEXT,      -- NULL until the cloud has named it
    awake_at             TEXT,
    -- the last wake that did not happen, and why (NULL: none on record)
    last_refusal         TEXT,
    last_refusal_code    TEXT,
    last_refusal_at      TEXT,
    last_slept_at        TEXT,
    -- wakes in a row that paid for a machine on which the model did not work
    failed_wakes         INTEGER NOT NULL DEFAULT 0
);

-- The agent harness (Phase 119, app/harness/). A session is one agent
-- conversation over one workspace. Everything the model was sent is
-- rebuilt from these rows, so they are append-only history: turns are
-- never edited except to ADD meta, and a compaction writes new rows
-- rather than rewriting old ones. NULL means "unknown" or "not reported"
-- throughout, never zero.
CREATE TABLE IF NOT EXISTS harness_sessions (
    id                    TEXT PRIMARY KEY,   -- "hs_" + 12 hex
    title                 TEXT NOT NULL,
    created_by            TEXT,               -- principal; NULL = unknown
    workspace_kind        TEXT NOT NULL,      -- local | remote_gpu | none
    workspace_root        TEXT,               -- NULL for none
    instance_id           TEXT,               -- remote_gpu only
    sandbox               TEXT NOT NULL,      -- host | docker | remote | none
    -- The image a docker session's commands run in, fixed when the session
    -- was created. NULL = not a docker session, or one created before this
    -- column (it uses config.yaml's harness.sandbox_image).
    sandbox_image         TEXT,
    -- The newest step when the session got another model (Phase 584); NULL:
    -- model_ref answered every step.
    model_since_step      INTEGER,
    -- The repository Manifold's git works on, found once when the session
    -- was created (JSON: git_dir, common_dir, work_tree, reason). A
    -- restarted backend uses it rather than finding the repository again,
    -- so a .git rewritten mid-session is refused, not followed. NULL = a
    -- session with no workspace, or one created before this column.
    git_pin_json          TEXT,
    model_ref             TEXT NOT NULL,      -- what gateway.plan() is asked for
    status                TEXT NOT NULL,      -- idle|running|waiting_approval|
                                              -- paused|completed|failed|cancelled
    status_reason         TEXT,               -- e.g. interrupted_by_restart
    -- The cached prefix: messages[0] and the tools array, frozen at
    -- creation byte for byte (the one sanctioned rewrite is the native ->
    -- fallback switch before the first assistant turn).
    system_prompt         TEXT NOT NULL,
    tools_json            TEXT NOT NULL,      -- canonical JSON list
    system_prompt_hash    TEXT NOT NULL,      -- sha256 of system_prompt, a newline,
                                              -- then tools_json
    tool_mode             TEXT NOT NULL,      -- native | fallback
    tool_mode_reason      TEXT,
    context_window        INTEGER,            -- NULL = unknown
    context_window_source TEXT,               -- server | request | config_default
                                              -- | assumed | observed_truncation
    max_output_tokens     INTEGER NOT NULL,
    temperature           REAL,
    gated_classes_json    TEXT NOT NULL,      -- JSON list
    mcp_servers_json      TEXT NOT NULL,      -- JSON list of server names
    manifold_ops          INTEGER NOT NULL DEFAULT 1,
    parent_session_id     TEXT,
    forked_from_step      INTEGER,
    token_budget          INTEGER,            -- NULL = no cap
    tokens_used           INTEGER NOT NULL DEFAULT 0,
    tokens_estimated      INTEGER NOT NULL DEFAULT 0, -- 1 once any counted call
                                                      -- lacked reported usage
    spend_limit_usd       REAL,               -- NULL = no cap
    -- The model-reported prompt_tokens of the last call, and the
    -- prefix_epoch that call was made in. The count describes the context
    -- only while the epoch still matches; a compaction clears it.
    last_prompt_tokens    INTEGER,            -- NULL = not reported
    last_call_epoch       INTEGER,            -- NULL = no reported call
    last_error            TEXT,
    prefix_epoch          INTEGER NOT NULL DEFAULT 0, -- bumps on each compaction
                                                      -- and on the fallback switch
    steps_this_run        INTEGER NOT NULL DEFAULT 0,
    -- Bumped by every run start (a compare-and-set). A run's last-resort
    -- "failed" write names its own run_seq, so a run that has already
    -- been replaced can never overwrite its successor's status.
    run_seq               INTEGER NOT NULL DEFAULT 0,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS harness_turns (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL,
    step_index        INTEGER NOT NULL,   -- 0,1,2,... per session, allocated
                                          -- inside the INSERT itself
    role              TEXT NOT NULL,      -- user | assistant | tool | compaction
    content           TEXT,               -- what the model sees
    reasoning_content TEXT,
    tool_calls_json   TEXT,               -- assistant: [{id,name,arguments}]
    tool_call_id      TEXT,               -- tool turns
    tool_name         TEXT,               -- tool turns
    usage_json        TEXT,               -- raw usage as sent; NULL = not reported
    latency_ms        INTEGER,
    cached_tokens     INTEGER,            -- NULL = not reported
    meta_json         TEXT,               -- reminder, interrupted, synthetic, ...
    created_at        TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_harness_turns_step
    ON harness_turns(session_id, step_index);

CREATE TABLE IF NOT EXISTS harness_checkpoints (
    id                 TEXT PRIMARY KEY,  -- "ckpt_" + 12 hex
    session_id         TEXT NOT NULL,
    step_index         INTEGER NOT NULL,  -- the assistant step that triggered it
    git_ref            TEXT NOT NULL,     -- refs/manifold/checkpoints/<sid>/<step>
    base_commit        TEXT,              -- HEAD then; NULL = repo had no commits
    commit_sha         TEXT NOT NULL,
    files_changed_json TEXT,
    kind               TEXT NOT NULL,     -- HARNESS_CHECKPOINT_KINDS
    -- {helper: its integrated_commit} for the helpers whose work was merged
    -- into this folder by then: what a rollback to here makes true again.
    merged_json        TEXT,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_ckpt_session
    ON harness_checkpoints(session_id, step_index);

-- The session's event log: the durable feed behind the SSE stream and the
-- long-poll. Streamed text arrives as coalesced *_delta rows, which are
-- pruned once the turn that carries the full text is saved.
CREATE TABLE IF NOT EXISTS harness_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    at          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    data        TEXT NOT NULL             -- JSON object
);
CREATE INDEX IF NOT EXISTS idx_harness_events_session
    ON harness_events(session_id, id);

-- Messages waiting for the model: steering sent while a run is busy, and
-- system notes (e.g. "workspace rolled back"). Taken once, at a safe
-- boundary of the run loop.
CREATE TABLE IF NOT EXISTS harness_inbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    content     TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'user',   -- user | note
    created_by  TEXT,
    created_at  TEXT NOT NULL,
    consumed_at TEXT                            -- NULL = not taken yet
);
CREATE INDEX IF NOT EXISTS idx_harness_inbox_session
    ON harness_inbox(session_id, consumed_at);

-- Phase 120: durable shared swarm/agent session contexts (replaces the
-- in-memory-only dict in agent_context.py). Carries optimistic version
-- locking and principal ownership; holds NO secrets.
CREATE TABLE IF NOT EXISTS agent_contexts (
    session_id                   TEXT PRIMARY KEY,
    protocol                     TEXT,
    owner                        TEXT,
    version                      INTEGER NOT NULL DEFAULT 1,
    workspace_environment_json   TEXT NOT NULL DEFAULT '{}',
    active_gpu_connections_json  TEXT NOT NULL DEFAULT '{}',
    task_graphs_json             TEXT NOT NULL DEFAULT '{}',
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
    last_seen_epoch              REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_contexts_last_seen
    ON agent_contexts(last_seen_epoch);

-- Phase 120: multi-agent & multi-LoRA swarm subagents (each backed by a real
-- harness_sessions row so turns, events, checkpoints, approvals and restart
-- recovery work identically to top-level sessions).
CREATE TABLE IF NOT EXISTS harness_subagents (
    session_id         TEXT PRIMARY KEY,
    parent_session_id  TEXT NOT NULL,
    root_session_id    TEXT NOT NULL,
    depth              INTEGER NOT NULL DEFAULT 1,
    role               TEXT NOT NULL,
    workspace_mode     TEXT NOT NULL,           -- read_only | worktree | inherit | none
    worktree_path      TEXT,
    base_commit        TEXT,                    -- exactly what the copy started with
    integrated_commit  TEXT,                    -- the copy as last merged (phase 134)
    saved_commit       TEXT,                    -- unmerged work of a deleted copy
    worktree_state     TEXT NOT NULL DEFAULT 'none', -- none | active | integrated | cleaned | conflict
    lora_name          TEXT,
    lora_path          TEXT,
    max_steps          INTEGER,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_subagents_parent
    ON harness_subagents(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_harness_subagents_root
    ON harness_subagents(root_session_id);

-- Phase 121: explicit hybrid local <-> cloud-GPU escalation policy per session.
-- A session escalates ONLY when a policy row exists here; never silently.
CREATE TABLE IF NOT EXISTS harness_tier_policies (
    session_id                   TEXT PRIMARY KEY,
    fast_model                   TEXT NOT NULL,
    deep_model                   TEXT NOT NULL,
    auto_escalate_after_failures INTEGER NOT NULL DEFAULT 2,
    max_escalations              INTEGER NOT NULL DEFAULT 5,
    require_approval             INTEGER NOT NULL DEFAULT 0,
    escalations_used             INTEGER NOT NULL DEFAULT 0,
    consecutive_failures         INTEGER NOT NULL DEFAULT 0,
    next_turn_escalated          INTEGER NOT NULL DEFAULT 0,
    pending_reason               TEXT,
    updated_at                   TEXT NOT NULL
);

-- Phase 126: commands a human allowed for the rest of ONE session
-- ("Approve and allow for this session"). A row is the exact command, the
-- folder it runs in and the sandbox, as the approved card showed them. A
-- shell call that matches a row runs without a new card; deleting the row
-- revokes it. Never copied to a fork: a fork is a new session and asks again.
CREATE TABLE IF NOT EXISTS harness_command_allows (
    id          TEXT PRIMARY KEY,   -- "allow_" + 12 hex
    session_id  TEXT NOT NULL,
    command     TEXT NOT NULL,      -- compared exactly, never as a pattern
    cwd         TEXT NOT NULL,      -- the resolved folder the command runs in
    sandbox     TEXT NOT NULL,      -- host | docker | remote
    approval_id TEXT NOT NULL,      -- the card whose approval granted it
    granted_by  TEXT NOT NULL,      -- the principal who approved it
    granted_at  TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_harness_command_allows_key
    ON harness_command_allows(session_id, command, cwd, sandbox);

-- Phase 567: model servers of somebody's own, reached at an address. The key of one
-- stands in .env (model_servers.key_name), never here.
CREATE TABLE IF NOT EXISTS model_servers (
    name        TEXT PRIMARY KEY,
    base_url    TEXT NOT NULL,
    created_by  TEXT,
    created_at  TEXT NOT NULL
);

-- The models on this computer that nobody stopped (Phase 583). `pid` is set while
-- one runs, so one that is set at a start is of a backend that crashed.
-- `process_began` tells its process from another one with the same number.
CREATE TABLE IF NOT EXISTS local_runners (
    id              TEXT PRIMARY KEY,
    engine          TEXT NOT NULL,
    model           TEXT NOT NULL,
    served_model    TEXT NOT NULL,
    port            INTEGER NOT NULL,
    context_length  INTEGER,
    started_at      TEXT NOT NULL,
    pid             INTEGER,
    process_began   TEXT,
    no_thinking     INTEGER
);

-- Phase 123: append-only, immutable Agent Run Capsules. Inserted once when
-- sealed; no update or delete API. Protected by SHA-256 verified on read.
CREATE TABLE IF NOT EXISTS agent_capsules (
    id                   TEXT PRIMARY KEY,
    schema_version       INTEGER NOT NULL DEFAULT 1,
    created_at           TEXT NOT NULL,
    created_by           TEXT,
    session_id           TEXT NOT NULL,
    parent_capsule_id    TEXT,
    eval_id              TEXT,
    candidate_label      TEXT,
    workspace_kind       TEXT NOT NULL DEFAULT 'none',
    workspace_git_commit TEXT,
    goal_prompt          TEXT NOT NULL,
    model_ref            TEXT NOT NULL,
    resolved_model       TEXT,
    hf_commit_sha        TEXT,
    serving_recipe_json  TEXT NOT NULL,
    trajectory_json      TEXT NOT NULL,
    final_git_patch      TEXT,
    verification_command TEXT,
    verification_passed  INTEGER,       -- 1=true, 0=false, NULL=not run
    metrics_json         TEXT NOT NULL,
    capsule_sha256       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_capsules_session
    ON agent_capsules(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_capsules_eval
    ON agent_capsules(eval_id);

-- Phase 123: automated multi-model shootout / replay evaluations.
CREATE TABLE IF NOT EXISTS harness_evals (
    id                 TEXT PRIMARY KEY,
    name               TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    created_by         TEXT,
    status             TEXT NOT NULL,   -- running|completed|failed|cancelled
    workspace_root     TEXT NOT NULL,
    max_steps_per_task INTEGER NOT NULL DEFAULT 12,
    budget_usd_cap     REAL,
    tasks_json         TEXT NOT NULL,
    candidates_json    TEXT NOT NULL,
    base_commit        TEXT,            -- the folder as it was at the start (phase 134)
    not_copied_json    TEXT,            -- [{path, reason}] that commit does not hold
    baselines_json     TEXT,            -- [{task_index, passed, output}]: checks before any work
    error              TEXT,
    finished_at        TEXT
);

CREATE TABLE IF NOT EXISTS harness_eval_runs (
    id                  TEXT PRIMARY KEY,
    eval_id             TEXT NOT NULL,
    task_index          INTEGER NOT NULL,
    task_id             TEXT NOT NULL,
    candidate_label     TEXT NOT NULL,
    model_ref           TEXT NOT NULL,
    lora_name           TEXT,
    session_id          TEXT,
    capsule_id          TEXT,
    status              TEXT NOT NULL,  -- pending|running|completed|failed|cancelled|skipped_budget
    verification_passed INTEGER,        -- 1=true, 0=false, NULL=not run
    check_output        TEXT,           -- what the check printed (phase 134)
    turns               INTEGER,
    tool_calls_total    INTEGER,
    tool_calls_valid    INTEGER,
    wall_seconds        REAL,
    estimated_cost_usd  REAL,
    error               TEXT,
    started_at          TEXT,
    finished_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_harness_eval_runs_eval
    ON harness_eval_runs(eval_id, task_index);
"""

# Phase 119: the agent harness's fixed vocabularies. One place, so the db
# layer and app/harness/ cannot drift apart.
HARNESS_SESSION_STATUSES = ("idle", "running", "waiting_approval", "paused",
                            "completed", "failed", "cancelled")
HARNESS_TURN_ROLES = ("user", "assistant", "tool", "compaction")
HARNESS_INBOX_KINDS = ("user", "note")
# auto: before a step's first change. pre_rollback and pre_integrate: the
# state from before a rollback, or before a helper's work was merged in.
HARNESS_CHECKPOINT_KINDS = ("auto", "pre_rollback", "pre_integrate")
# Streamed-text events. They are the only rows prune_harness_deltas may
# delete: the full text lives on in the turn rows.
HARNESS_DELTA_KINDS = ("reasoning_delta", "text_delta", "tool_output_delta")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def node_status_from_launch(launch_status: str | None,
                            connected_at: str | None) -> str | None:
    """A cluster node's own status, read off its launch row (Phase 118).

    booting       the create is being asked for, or the machine is coming
                  up and SSH has not answered yet
    provisioning  SSH answered; the box is installing its driver and
                  runtime (the launch is still 'booting', with connected_at)
    active        the launch passed the provisioning gate
    failed        the launch failed (its error says why)
    terminated    the launch was terminated

    None for a status this function does not know: a node is never given
    a word that was not established.
    """
    if launch_status in ("launching", "retrying"):
        return "booting"
    if launch_status == "booting":
        return "provisioning" if connected_at else "booting"
    if launch_status in ("active", "failed", "terminated"):
        return launch_status
    return None


def _brief_sha256(content: str) -> str:
    """The fingerprint that ties the project brief's recorded writer to the
    exact text they stored (project_brief.writer_content_sha256)."""
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _interval(start_iso: str | None, end_iso: str | None) -> float | None:
    """Seconds between two ISO timestamps, or None if either is missing."""
    if not start_iso or not end_iso:
        return None
    try:
        return (datetime.fromisoformat(end_iso)
                - datetime.fromisoformat(start_iso)).total_seconds()
    except (TypeError, ValueError):
        return None


class _Rows:
    """A cursor stand-in whose rows were fetched inside the DB lock."""

    def __init__(self, rows: list, rowcount: int):
        self._rows = rows
        self._i = 0
        self.rowcount = rowcount

    def fetchone(self):
        if self._i >= len(self._rows):
            return None
        row = self._rows[self._i]
        self._i += 1
        return row

    def fetchall(self):
        rest = self._rows[self._i:]
        self._i = len(self._rows)
        return rest

    def __iter__(self):
        return iter(self.fetchall())


class Database:
    def __init__(self, path: str):
        self._path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        # Additive migrations for databases created before a column existed
        # (CREATE TABLE IF NOT EXISTS does not alter existing tables).
        self._ensure_column("launches", "keep_alive",
                            "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("launches", "idle_timeout_seconds", "REAL")
        self._ensure_column("launches", "provider", "TEXT NOT NULL DEFAULT 'lambda'")
        # Phase 76: the two bounds on a launch whose stop was never observed.
        # Historical rows have neither, which spend.py reads as "unknown" and
        # caps at the boot timeout rather than letting a cost grow forever.
        self._ensure_column("launches", "last_seen_at", "TEXT")
        self._ensure_column("launches", "resolved_at", "TEXT")
        # Phase 76b: the opt-in maximum total lifetime, anchored on
        # launched_at. NULL (every historical row, and every launch that does
        # not ask for one) means no ceiling — nothing about the idle loop
        # changes for them.
        self._ensure_column("launches", "max_lifetime_seconds", "REAL")
        # Phase 119 review round 4: the session's pinned repository (see
        # the harness_sessions schema). NULL = rediscover, as before.
        self._ensure_column("harness_sessions", "git_pin_json", "TEXT")
        self._ensure_column("detached_commands", "keeps_awake",
                            "INTEGER NOT NULL DEFAULT 1")
        self._ensure_column("detached_commands", "reason", "TEXT")
        # Phase 129: the image a docker session was given (see the schema).
        self._ensure_column("harness_sessions", "sandbox_image", "TEXT")
        # The newest step when the session got another model (Phase 584).
        self._ensure_column("harness_sessions", "model_since_step", "INTEGER")
        # Phase 134: a helper's copy, as it was last merged, and the work a
        # deleted copy still held.
        self._ensure_column("harness_subagents", "integrated_commit", "TEXT")
        self._ensure_column("harness_subagents", "saved_commit", "TEXT")
        self._ensure_column("harness_checkpoints", "merged_json", "TEXT")
        # Phase 419: where a rollback went, so that the next one can go further.
        self._ensure_column("harness_checkpoints", "rolled_back_to", "TEXT")
        # Phase 579: set while the rollback or merge that it was saved for goes on.
        self._ensure_column("harness_checkpoints", "under_way_json", "TEXT")
        for column in ("base_commit", "not_copied_json", "baselines_json"):
            self._ensure_column("harness_evals", column, "TEXT")
        self._ensure_column("harness_eval_runs", "check_output", "TEXT")
        # Phase 119 review round 25: who wrote the project brief (see the
        # project_brief schema). NULL on every existing row = not recorded.
        self._ensure_column("project_brief", "updated_by", "TEXT")
        self._ensure_column("project_brief", "updated_by_role", "TEXT")
        self._ensure_column("project_brief", "writer_content_sha256", "TEXT")
        # Phase 97: a second ceiling anchored at active_at (health-check
        # pass) instead of launch acceptance - the bound on the part the
        # user actually controls. Agents were sizing max_lifetime as
        # "run + 40 minutes" by hand to absorb boot; folklore a platform
        # exists to absorb. NULL = unset, the default.
        self._ensure_column("launches", "max_active_seconds", "REAL")
        # Phase 110: the first moment SSH answered on this box. NOT the same
        # fact as active_at - on a stock-Ubuntu GCE image sshd is up minutes
        # before cloud-init has finished installing the driver and Docker -
        # and it is the anchor for the provisioning budget, so it lives in
        # the row rather than in memory: a backend restart must not hand a
        # half-provisioned box a fresh window. NULL on every historical row
        # and on any launch we never saw connect, which reads as "we never
        # observed SSH", not as "SSH came up at time zero".
        self._ensure_column("launches", "connected_at", "TEXT")
        # Phase 76b: a telemetry sample describes the whole box, not GPU 0.
        # Rows written before this exist and have both columns NULL, which
        # spend.idle_spend reads as "that span was never measured" rather
        # than as an idle span - the whole point of the columns being
        # nullable (see the schema comment above).
        self._ensure_column("telemetry_samples", "util_pct_mean", "REAL")
        self._ensure_column("telemetry_samples", "gpu_count", "INTEGER")
        # Auto-manage columns (Phase 24) for databases created earlier.
        self._ensure_column("tasks", "auto_manage",
                            "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("tasks", "gpu_type", "TEXT")
        self._ensure_column("tasks", "region", "TEXT")
        self._ensure_column("tasks", "filesystem", "TEXT")
        self._ensure_column("tasks", "launch_id", "TEXT")
        self._ensure_column("tasks", "lifecycle", "TEXT")
        self._ensure_column("tasks", "lifecycle_detail", "TEXT")
        self._ensure_column("tasks", "lifecycle_events", "TEXT")
        # Phase 35: pin a manual job to a specific instance (multi-GPU).
        self._ensure_column("tasks", "target_instance_id", "TEXT")
        # Phase 77: JSON list of task ids this job runs after. Set only at
        # enqueue, only referencing tasks that already exist, immutable after
        # - which makes cycles impossible by construction (an older task's
        # deps were frozen before this one existed). NULL = no dependencies,
        # so every historical row keeps its exact old behavior.
        self._ensure_column("tasks", "depends_on", "TEXT")
        # Phase 79: who caused this row. A principal name; NULL on every
        # historical row (rendered as unattributed, never guessed). Launches
        # inherit through the chain: an auto-managed job's launch carries the
        # job creator's name, a watch's auto-launch the watch creator's.
        self._ensure_column("launches", "created_by", "TEXT")
        self._ensure_column("tasks", "created_by", "TEXT")
        # P1: immutable execution records. Historical tasks deliberately keep
        # NULL: a capsule is evidence captured at submission, never inferred
        # after the fact.
        self._ensure_column("tasks", "capsule_id", "TEXT")
        # Phase 114. storage_mode: where a dispatched task's files actually
        # went - persistent | ephemeral_cache | scratch - recorded at
        # dispatch (NULL = not dispatched yet, or dispatched before this
        # column existed; never inferred). provider: the cloud an
        # auto-managed job (or a watch) launches on, frozen at submission so
        # a later default-provider flip cannot move it; NULL on older rows
        # means Lambda, which is all they could ever have meant.
        self._ensure_column("tasks", "storage_mode", "TEXT")
        self._ensure_column("tasks", "provider", "TEXT")
        # Phase 115. A deploy that launches its own GPU enqueues the server
        # against the LAUNCH (the instance id does not exist yet); the
        # dispatcher runs it on that launch's machine once it is active,
        # and fails it with the reason if the launch ends first.
        self._ensure_column("tasks", "target_launch_id", "TEXT")
        # Phase 325: the agent session that queued an auto-managed job. The
        # machine launched for it counts towards that session's spend limit.
        self._ensure_column("tasks", "for_session", "TEXT")
        # Phase 326: only gpu_type itself, none of config.yaml's fallback
        # types: a person was asked for this type and its price.
        self._ensure_column("tasks", "exact_type", "INTEGER")
        # Phase 408: this job may stop a server that leaves it no GPU memory.
        self._ensure_column("tasks", "stop_server", "INTEGER")
        # Phase 491: the files that came with the job, as JSON (job_files.py).
        self._ensure_column("tasks", "files", "TEXT")
        # Phase 492: how the copy of what it wrote went, as JSON (job_results.py).
        # NULL when nobody asked for one.
        self._ensure_column("tasks", "results", "TEXT")
        # Phase 118: a cluster group's members. Every member of one
        # distributed run (a head and its workers) shares group_id;
        # group_rank is the node rank it runs on (0 = head) and group_role
        # "head" or "worker". NULL on every task that is not a member,
        # which is every task written before this phase.
        self._ensure_column("tasks", "group_id", "TEXT")
        self._ensure_column("tasks", "group_rank", "INTEGER")
        self._ensure_column("tasks", "group_role", "TEXT")
        self._ensure_column("watches", "provider", "TEXT")
        self._ensure_column("watches", "created_by", "TEXT")
        self._ensure_column("watches", "launch_id", "TEXT")     # Phase 274
        self._ensure_column("watches", "detail", "TEXT")
        self._ensure_column("watches", "free_in", "TEXT")       # Phase 556
        self._ensure_column("agent_runs", "created_by", "TEXT")
        self._ensure_column("agent_runs", "resumed_at", "TEXT")
        self._ensure_column("agent_runs", "doing", "TEXT")
        # Phase 453. NULL on the runs before: nobody counted.
        self._ensure_column("agent_runs", "token_budget", "INTEGER")
        self._ensure_column("agent_runs", "tokens_used", "INTEGER")
        self._ensure_column("agent_runs", "tokens_estimated", "INTEGER")
        # Phase 94: what this box is FOR, in the launcher's own words. Free
        # text, carried into the instances payload so a reader who did not
        # launch it can tell work from waste. NULL on historical rows and
        # never inferred: an empty purpose reads as "nobody said", which is
        # the honest answer and the one that makes a reader ask rather than
        # assume. See DECISIONS.md - an agent read an unattributed box as a
        # stray and terminated a model that was still loading.
        self._ensure_column("launches", "purpose", "TEXT")
        # Phase 103: the EXTRA filesystems attached alongside the primary
        # `filesystem` column, as a JSON list. NULL means "this row says
        # nothing about extras" - every launch written before 103, and every
        # single-filesystem launch since - so readers get the key absent
        # rather than an empty list that would claim we looked and found
        # none. The primary stays in its own column: templates, sync and
        # the file routes all key on it.
        self._ensure_column("launches", "extra_filesystems", "TEXT")
        # Phase 104: the setup script this launch hands its own box, run
        # once when the instance is up (see bootstrap.py). NULL when none
        # was given, and an empty string is stored as NULL rather than as
        # "": "" and "no bootstrap" are the same fact, and keeping two
        # spellings of it would give every reader a second thing to check.
        self._ensure_column("launches", "bootstrap", "TEXT")
        # Phase 117 review: a create call whose outcome is not known. The
        # time of that call and the name a machine from it would carry.
        # Written just BEFORE every create call and cleared in the same
        # UPDATE that records its answer (an instance id, or a refusal
        # that means nothing was started), so on a launching/retrying row
        # they mean "a create is in flight right now" (review, round
        # three). They stay on a 'failed' row whose create timed out, was
        # failed mid-request by the cloud, or was cut off by a backend
        # restart. Such a launch may still have a machine: the reconcile
        # sweep looks for one by this name, binds it to the row if it
        # appears, and stamps resolved_at if it has not appeared after a
        # grace period. Until then nothing reads the row as "nothing was
        # started".
        self._ensure_column("launches", "create_unconfirmed_at", "TEXT")
        self._ensure_column("launches", "create_unconfirmed_name", "TEXT")
        # Phase 118, review round seven: POSITIVE evidence that this
        # launch's SSH never answered. Written only where Manifold closes a
        # launch knowing that (the box never became active in time, it came
        # up 'unhealthy', or its SSH never accepted a connection), and
        # cleared the first time its SSH does answer. NULL is NOT "it
        # answered": it is every historical row, every launch that never
        # got that far, and every launch whose answer Manifold did not see
        # (a machine bound to its row after its connection was already up).
        # The cluster ceiling reads it, and only it, to tell a node that
        # ran nothing (safe to take down unreachable) from one that may
        # hold files (wait for it).
        self._ensure_column("launches", "ssh_unanswered_at", "TEXT")
        # Phase 431: the private key file on this computer that opens the
        # machine. NULL: nobody compared. It is read by launch_key_file only.
        self._ensure_column("launches", "ssh_key_file", "TEXT")
        # Phase 489: what whoever launched it called the machine. NULL: nobody
        # gave a name, or the row is older.
        self._ensure_column("launches", "name", "TEXT")
        # When it failed (Phase 565). NULL on what failed before.
        self._ensure_column("launches", "failed_at", "TEXT")
        # Phase 273: what makes an alias stop waking after wakes in vain.
        self._ensure_column("autowake_aliases", "failed_wakes",
                            "INTEGER NOT NULL DEFAULT 0")
        # Phase 80: a principal's role. Pre-80 rows default to operator -
        # exactly what a minted token could do before roles existed (act,
        # but not manage credentials or policy).
        self._ensure_column("api_principals", "role",
                            "TEXT NOT NULL DEFAULT 'operator'")
        # Phase 81: an ENFORCED per-principal hourly ceiling (NULL = none).
        # Unlike the advisory monthly wallet, this is a rate guard in the
        # orchestrator: a launch that would push this principal's
        # attributed hourly burn past it is refused. Chain attribution
        # makes it bind - auto-manage and watch launches count against
        # whoever caused them.
        self._ensure_column("api_principals", "max_hourly_spend_usd", "REAL")
        # Phase 36: runs whose spend actions pause for human approval.
        self._ensure_column("agent_runs", "require_approval",
                            "INTEGER NOT NULL DEFAULT 0")
        # Phase 37: WHICH actions this run gates (JSON list). require_approval
        # above stays as the derived "is anything gated" flag, so old rows and
        # old clients keep working.
        self._ensure_column("agent_runs", "approval_policy", "TEXT")
        # Phase 144: where to go on reading a job's log after the link broke.
        self._ensure_column("task_logs", "box_line", "INTEGER")
        self._ensure_column("notifications", "cleared", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("notifications", "files", "TEXT")
        # Phase 445: how full a volume was when a machine could last look.
        self._ensure_column("volumes", "used_bytes", "INTEGER")
        self._ensure_column("volumes", "used_at", "TEXT")
        self._ensure_column("local_runners", "no_thinking", "INTEGER")
        self._migrate_clusters_phase118()
        self._summarize_unsummarized_capsule_results()
        self._lock = threading.Lock()

    def open_path(self) -> str:
        """The file this connection is ACTUALLY writing to.

        Asked of SQLite rather than trusted from a caller's argument, because
        the mock seeder gates on it before fabricating money and a gate that
        checks a passed-in string can be handed one that names a different
        file than the connection is open on. 'main' is the schema a plain
        connect() opens; '' means there is no file behind it (:memory:).
        """
        for _, schema, file in self._execute("PRAGMA database_list").fetchall():
            if schema == "main":
                return file or ""
        return self._path

    def _ensure_column(self, table: str, column: str, decl: str) -> None:
        cols = [r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")]
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            self._conn.commit()

    # Phase 118: the columns a cluster of N nodes needs, all nullable. NULL
    # is the honest value on every row written before them: a historical
    # workspace has no recorded owner, no mesh, and nothing measured about
    # one.
    _CLUSTER_COLUMNS_118 = (
        # Who launched it and where: the ownership guard on teardown and
        # the provider every node shares.
        ("provider", "TEXT"),
        ("created_by", "TEXT"),
        ("connection_mode", "TEXT"),
        # The private network between the nodes. mesh_mode is NULL on a
        # one-node cluster (it has no mesh); mesh_cidr stays NULL until the
        # mesh stage allocates a range; mesh_state is
        # pending|configuring|ready|degraded.
        ("mesh_mode", "TEXT"),
        ("mesh_cidr", "TEXT"),
        ("mesh_state", "TEXT"),
        ("mesh_error", "TEXT"),
        # Why the cluster has the status it has, in one sentence per node
        # that is not well (the reconcile sweep writes it).
        ("status_detail", "TEXT"),
        # A teardown was asked for (by whom), and may not have finished:
        # a node blocked on unsaved files keeps the cluster alive.
        ("teardown_requested_at", "TEXT"),
        ("teardown_requested_by", "TEXT"),
        # The mesh stage (Phase 118, stage 2a). mesh_port is the UDP port
        # the nodes' boot firewall admits, recorded at launch. The stage
        # starts its clock (mesh_started_at) when every node is up and
        # connected; mesh_checked_at is its last check, and mesh_report
        # that check's per-node and per-pair findings as JSON. Never key
        # material: the keys live in the backend's memory only.
        ("mesh_port", "INTEGER"),
        ("mesh_started_at", "TEXT"),
        ("mesh_checked_at", "TEXT"),
        ("mesh_report", "TEXT"),
    )
    _CLUSTER_NODE_COLUMNS_118 = (
        # manifold-c-<cluster id>-n<rank>: the name the node's machine is
        # created under, and the name it would join a tailnet under.
        ("hostname", "TEXT"),
        ("mesh_ip", "TEXT"),
        ("mesh_state", "TEXT"),
        ("mesh_error", "TEXT"),
        ("nccl_interface", "TEXT"),
        # The node's own reason for its status (a failed boot's error).
        ("status_detail", "TEXT"),
    )

    def _migrate_clusters_phase118(self) -> None:
        """Add the Phase 118 cluster columns, idempotently.

        One data step rides along, run only on the open that adds
        cluster_nodes.hostname (a database from before Phase 118):
        cluster_nodes.status used to be written once, when the node was
        added, and then hidden on every read behind its launch row's
        status. From Phase 118 the column is the node's own status and is
        shown as such, so the frozen values are replaced by what each
        launch row says now. Without it, a terminated workspace from
        before the upgrade would show its node as 'launching' forever.
        """
        node_cols = [r[1] for r in self._conn.execute(
            "PRAGMA table_info(cluster_nodes)")]
        backfill = "hostname" not in node_cols
        for column, decl in self._CLUSTER_COLUMNS_118:
            self._ensure_column("clusters", column, decl)
        for column, decl in self._CLUSTER_NODE_COLUMNS_118:
            self._ensure_column("cluster_nodes", column, decl)
        if not backfill:
            return
        rows = self._conn.execute(
            """SELECT n.cluster_id, n.instance_id, l.status, l.connected_at
                 FROM cluster_nodes n
                 LEFT JOIN launches l ON l.id = n.instance_id""").fetchall()
        for cluster_id, launch_id, launch_status, connected_at in rows:
            status = node_status_from_launch(launch_status, connected_at)
            if status is None:
                continue        # no launch row, or a status we do not know
            self._conn.execute(
                "UPDATE cluster_nodes SET status = ? "
                "WHERE cluster_id = ? AND instance_id = ?",
                (status, cluster_id, launch_id))
        self._conn.commit()

    def _summarize_unsummarized_capsule_results(self) -> None:
        """Give every stored result its list summary (see the schema).

        A result written before the summary table existed has none, and
        the capsule list would show its run as never settled. Checked on
        every open, not once: a build from before this table can still be
        pointed at the same database and write a result without one. The
        check reads ids only. A result is loaded and parsed only when its
        summary is missing, one at a time, here at startup and never on
        the event loop.
        """
        missing = self._conn.execute(
            """SELECT r.capsule_id
                 FROM run_capsule_results r
            LEFT JOIN run_capsule_result_summaries s
                   ON s.capsule_id = r.capsule_id
                WHERE s.capsule_id IS NULL""").fetchall()
        for (capsule_id,) in missing:
            row = self._conn.execute(
                "SELECT recorded_at, status, result_json "
                "FROM run_capsule_results WHERE capsule_id = ?",
                (capsule_id,)).fetchone()
            try:
                result = json.loads(row["result_json"])
            except ValueError:
                result = None
            if not isinstance(result, dict) or not result.get("status"):
                # Not a readable record. The row's own status column is
                # all that can be said: the run did settle, and its
                # runtime and cost are unknown (NULL), not zero.
                result = {"status": row["status"]}
            self._conn.execute(
                self._INSERT_RESULT_SUMMARY,
                (capsule_id, row["recorded_at"],
                 *self._result_summary(result)))
        self._conn.commit()

    # The facts of a result that the capsule list shows. One place, so the
    # copy written at settlement, the backfill above and the detail view's
    # comparison cannot drift apart.
    RESULT_SUMMARY_FIELDS = ("status", "runtime_seconds", "actual_cost_cents")

    _INSERT_RESULT_SUMMARY = (
        "INSERT OR IGNORE INTO run_capsule_result_summaries "
        "(capsule_id, recorded_at, status, runtime_seconds, "
        "actual_cost_cents) VALUES (?, ?, ?, ?, ?)")

    @classmethod
    def _result_summary(cls, result: dict) -> tuple:
        return tuple(result.get(field) for field in cls.RESULT_SUMMARY_FIELDS)

    def close(self) -> None:
        self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> "_Rows":
        """Execute one statement and return its MATERIALIZED result.

        The lock used to cover execute+commit but the returned cursor was
        consumed at the call site, OUTSIDE the lock - and cursors on a
        shared sqlite3 connection are reset by the next statement from any
        thread. The app itself is single-threaded asyncio, but tests drive
        the queue and db directly from the pytest thread while the app
        loop runs, and on loaded CI runners the fetch lost that race twice
        in one day (a task row read back as None / NULL-parameters).
        Fetching inside the lock closes the window; _Rows keeps the
        cursor-shaped surface (fetchone/fetchall/rowcount) so none of the
        ~100 call sites change.
        """
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall() if cur.description is not None else []
            self._conn.commit()
            return _Rows(rows, cur.rowcount)

    # -- launches ------------------------------------------------------------

    def create_launch(
        self,
        *,
        requested_type: str,
        region: str,
        filesystem: str | None,
        connection_mode: str,
        hourly_rate_cents: int,
        idle_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        max_active_seconds: float | None = None,
        provider: str = "lambda",
        launch_id: str | None = None,
        created_at: str | None = None,
        created_by: str | None = None,
        purpose: str | None = None,
        extra_filesystems: list[str] | None = None,
        bootstrap: str | None = None,
        ssh_key_file: str | None = None,
        name: str | None = None,
    ) -> str:
        """Insert a launch row and return its id.

        `launch_id` and `created_at` default to a fresh id and the current
        time, which is what the live launch path wants and what every caller
        but one passes. The exception is the mock-history seeder, whose rows
        must carry greppable `seed-` ids and sit at fabricated times inside
        the demo window. Two optional parameters here are the boring way to
        give it that; the alternative (the seeder reaching in from outside
        to rebind this module's `uuid` and `utcnow`) made a fixture's needs
        into a live writer's hazard.
        """
        launch_id = launch_id or uuid.uuid4().hex[:12]
        self._execute(*self._launch_insert(
            launch_id=launch_id, requested_type=requested_type,
            region=region, filesystem=filesystem,
            connection_mode=connection_mode,
            hourly_rate_cents=hourly_rate_cents,
            idle_timeout_seconds=idle_timeout_seconds,
            max_lifetime_seconds=max_lifetime_seconds,
            max_active_seconds=max_active_seconds, provider=provider,
            created_at=created_at, created_by=created_by, purpose=purpose,
            extra_filesystems=extra_filesystems, bootstrap=bootstrap,
            ssh_key_file=ssh_key_file, name=name))
        return launch_id

    @staticmethod
    def _launch_insert(
        *,
        launch_id: str,
        requested_type: str,
        region: str,
        filesystem: str | None,
        connection_mode: str,
        hourly_rate_cents: int,
        idle_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        max_active_seconds: float | None = None,
        provider: str = "lambda",
        created_at: str | None = None,
        created_by: str | None = None,
        purpose: str | None = None,
        extra_filesystems: list[str] | None = None,
        bootstrap: str | None = None,
        ssh_key_file: str | None = None,
        name: str | None = None,
    ) -> tuple[str, tuple]:
        """The one INSERT that writes a launch row, as (sql, params).

        Shared by create_launch and create_cluster_with_nodes (Phase 118),
        so a cluster node's launch row is written by exactly the statement
        every other launch is: a second copy would drift on the next
        column."""
        return (
            """INSERT INTO launches
               (id, provider, created_at, requested_type, region, filesystem,
                connection_mode, hourly_rate_cents, status,
                idle_timeout_seconds, max_lifetime_seconds,
                max_active_seconds, created_by, purpose, extra_filesystems,
                bootstrap, ssh_key_file, name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'launching', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (launch_id, provider, created_at or utcnow(), requested_type,
             region, filesystem, connection_mode, hourly_rate_cents,
             idle_timeout_seconds, max_lifetime_seconds, max_active_seconds,
             created_by, (purpose or "").strip() or None,
             json.dumps(extra_filesystems) if extra_filesystems else None,
             # The script is stored VERBATIM (it is a file the box will run;
             # stripping it would edit the user's code), but a blank one is
             # NULL: "no bootstrap" has exactly one spelling.
             bootstrap if (bootstrap or "").strip() else None, ssh_key_file,
             (name or "").strip() or None),
        )

    @staticmethod
    def _launch_dict(row: sqlite3.Row) -> dict:
        """A launch row as a dict, with the JSON column decoded.

        extra_filesystems (Phase 103) is ABSENT when the column is NULL,
        which is the case for every row written before the column existed
        AND for every launch that attached only the primary filesystem. We
        cannot tell those two apart, so the honest answer is no key at all -
        an empty list would tell a reader we checked this box and found no
        extra mounts, which for an old row is a guess.
        """
        launch = dict(row)
        launch.pop("ssh_key_file", None)    # a path on this computer: no client's
        if launch.get("name") is None:      # nobody gave one, or an older row
            launch.pop("name", None)
        raw = launch.pop("extra_filesystems", None)
        if raw:
            launch["extra_filesystems"] = json.loads(raw)
        return launch

    def update_launch(self, launch_id: str, **fields: Any) -> None:
        allowed = {
            "status", "attempts", "error", "lambda_instance_id",
            "launched_type", "hourly_rate_cents",
            "launched_at", "connected_at", "active_at", "terminated_at",
            "keep_alive",
            "idle_timeout_seconds", "last_seen_at", "resolved_at",
            "max_lifetime_seconds", "max_active_seconds",
            "create_unconfirmed_at", "create_unconfirmed_name",
            "ssh_unanswered_at", "failed_at",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown launch fields: {unknown}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values())
        if fields.get("status") == "failed" and "failed_at" not in fields:
            # When it failed, not when its reason was worded again.
            cols += ", failed_at = CASE status WHEN 'failed' THEN failed_at ELSE ? END"
            values.append(utcnow())
        self._execute(
            f"UPDATE launches SET {cols} WHERE id = ?", (*values, launch_id))

    def launched_since(self, since: str | None, *, provider: str | None,
                       instance_type: str, created_by: str | None,
                       region: str | None = None) -> str | None:
        """The launch with which somebody got such a machine after `since`,
        when a launch of theirs had failed or a watch had found one (Phase
        565): there is nothing left to do about those. None: there is none."""
        if not since:
            return None
        row = self._execute(
            """SELECT id FROM launches
               WHERE created_at >= ? AND provider = ? AND created_by IS ?
                 AND ? IN (requested_type, launched_type)
                 AND (? IS NULL OR region = ?)
                 AND lambda_instance_id IS NOT NULL
               ORDER BY created_at LIMIT 1""",
            (since, provider or "lambda", created_by, instance_type, region, region),
        ).fetchone()
        return row["id"] if row else None

    def get_launch(self, launch_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM launches WHERE id = ?", (launch_id,)
        ).fetchone()
        return self._launch_dict(row) if row else None

    def launch_key_file(self, instance_id: str) -> str | None:
        row = self._execute(
            "SELECT ssh_key_file FROM launches WHERE lambda_instance_id = ? "
            "ORDER BY created_at DESC LIMIT 1", (instance_id,)).fetchone()
        return row["ssh_key_file"] if row else None

    def list_launches(self) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM launches ORDER BY created_at DESC"
        ).fetchall()
        return [self._launch_dict(r) for r in rows]

    def a_machine_is_on(self) -> bool:
        """Whether a launch is under way or has a machine that has not ended."""
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        return self._execute(
            f"SELECT 1 FROM launches WHERE status IN ({marks}) LIMIT 1",
            LIVE_LAUNCH_STATUSES).fetchone() is not None

    def note_adopted_filesystem(self, instance_id: str, filesystem: str) -> None:
        self._execute(
            "INSERT OR REPLACE INTO adopted_filesystems VALUES (?, ?)",
            (instance_id, filesystem))

    def filesystem_of(self, instance_id: str) -> str | None:
        """The filesystem of a machine, as it was launched with or, for one
        that Manifold did not launch, as its cloud says (Phase 433). '': it
        has none. None: nobody knows."""
        launch = self.find_launch_by_instance(instance_id)
        if launch is not None:
            return launch.get("filesystem") or ""
        row = self._execute(
            "SELECT filesystem FROM adopted_filesystems WHERE instance_id = ?",
            (instance_id,)).fetchone()
        return row["filesystem"] if row else None

    def launches_with_filesystem(self) -> list[dict]:
        """The machines that run or are coming up with a filesystem."""
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        rows = self._execute(
            f"SELECT * FROM launches WHERE status IN ({marks}) "
            f"AND COALESCE(filesystem, '') != ''", LIVE_LAUNCH_STATUSES).fetchall()
        return [self._launch_dict(r) for r in rows]

    def had_by_a_machine_since(self, filesystem: str, since: str) -> bool:
        """Whether a machine has this filesystem, or had it after `since`. True
        also when nobody saw that it ended."""
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        return self._execute(
            f"SELECT 1 FROM launches WHERE filesystem = ? AND (status IN ({marks}) OR "
            f"(lambda_instance_id IS NOT NULL AND "
            f"COALESCE(terminated_at, resolved_at, '9') > ?)) LIMIT 1",
            (filesystem, *LIVE_LAUNCH_STATUSES, since)).fetchone() is not None

    def pending_launch_count(self) -> int:
        """How MANY launches are admitted but not yet visible on the cloud.

        The concurrency guard adds these to the cloud's running count:
        cluster nodes launch in detached tasks, so without this N sibling
        launches admitted in the same window would each see the same
        baseline and all pass a 1-instance limit. Rows that already have a
        lambda_instance_id are cloud-visible and counted there instead —
        the two sets never overlap."""
        row = self._execute(
            """SELECT COUNT(*) AS n FROM launches
                WHERE status IN ('launching', 'retrying')
                  AND lambda_instance_id IS NULL""",
        ).fetchone()
        return row["n"] or 0

    def pending_launch_spend_cents(self) -> int:
        """The hourly SPEND of those same admitted-but-not-yet-visible
        launches. The budget guard adds this to the cloud's running spend,
        exactly parallel to pending_launch_count on the concurrency axis:
        without it, two quick launches both see the same spend baseline and
        both admit, blowing past the budget. create_launch stamps the
        requested rate on the 'launching' row, so pending rows carry a
        price; and since they have no lambda_instance_id they are not
        cloud-visible, so this never double-counts with `running`."""
        row = self._execute(
            """SELECT COALESCE(SUM(hourly_rate_cents), 0) AS c FROM launches
                WHERE status IN ('launching', 'retrying')
                  AND lambda_instance_id IS NULL""",
        ).fetchone()
        return row["c"] or 0

    def open_creates_named(self, provider: str, name: str, *,
                           exclude_id: str) -> list[dict]:
        """Other launch rows on `provider` whose create under `name` may
        have made a machine nobody has bound yet (Phase 117 review, round
        three): a create in flight right now (launching/retrying, stamped
        before the call, no instance id yet), or a create whose outcome is
        unknown and not yet settled. The reconcile sweep will not decide
        which of several such launches a machine of that name belongs to.

        A 'terminated' row (a cluster node cancelled mid-create) is not
        counted: nothing ever settles it, and counting it would block the
        name for good."""
        rows = self._execute(
            """SELECT * FROM launches
                WHERE provider = ?
                  AND create_unconfirmed_name = ?
                  AND id != ?
                  AND lambda_instance_id IS NULL
                  AND resolved_at IS NULL
                  AND create_unconfirmed_at IS NOT NULL
                  AND status IN ('launching', 'retrying', 'failed')""",
            (provider, name, exclude_id),
        ).fetchall()
        return [self._launch_dict(r) for r in rows]

    def tracked_live_launches(self, provider: str) -> list[dict]:
        """Launch rows on `provider` that Manifold believes are holding a
        machine right now: they have an instance id and have not been seen
        to end. The capacity guard's FLOOR for a provider it cannot list
        (Phase 114) - what we know we started. It misses anything started
        outside Manifold, and until reconcile notices it still counts a box
        someone terminated in the cloud's own console (the safe direction
        for a guard). Disjoint from pending_launch_count (which requires no
        instance id)."""
        rows = self._execute(
            """SELECT * FROM launches
                WHERE provider = ?
                  AND lambda_instance_id IS NOT NULL
                  AND status IN ('launching', 'retrying', 'booting',
                                 'active')""",
            (provider,),
        ).fetchall()
        return [self._launch_dict(r) for r in rows]

    def live_launches_on(self, provider: str) -> list[dict]:
        """Every launch on this cloud that is under way or has a machine that
        did not end. One without a machine yet has no instance id."""
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        rows = self._execute(
            f"SELECT * FROM launches WHERE provider = ? AND status IN ({marks})",
            (provider, *LIVE_LAUNCH_STATUSES)).fetchall()
        return [self._launch_dict(r) for r in rows]

    def principal_pending_spend_cents(self, created_by: str) -> int:
        """pending_launch_spend_cents, filtered to one principal's
        admitted-but-not-yet-visible launches (Phase 81: the per-principal
        ceiling needs the same double-admit protection as the global
        budget guard)."""
        row = self._execute(
            """SELECT COALESCE(SUM(hourly_rate_cents), 0) AS c FROM launches
                WHERE status IN ('launching', 'retrying')
                  AND lambda_instance_id IS NULL
                  AND created_by = ?""",
            (created_by,),
        ).fetchone()
        return row["c"] or 0

    def mark_launches_seen(self, instance_ids: list[str]) -> None:
        """Stamp last_seen_at on the launches behind these live instances.

        Called from the reconcile sweep, which already has the live id list in
        hand, so this is near-free. Its whole job is to leave evidence: when a
        launch later turns out to have stopped unobserved, last_seen_at is the
        only honest LOWER bound on how long it billed (see spend.py). Without
        it the cheapest defensible answer is "we have no idea"."""
        if not instance_ids:
            return
        placeholders = ", ".join("?" for _ in instance_ids)
        self._execute(
            f"""UPDATE launches SET last_seen_at = ?
                 WHERE lambda_instance_id IN ({placeholders})""",
            (utcnow(), *instance_ids),
        )

    # -- cost/utilization intelligence (read-only; off the launch path) --------

    def task_durations(self, template: str, gpu_type: str) -> list[float]:
        """Runtimes (seconds) of PAST successful runs of `template` on
        `gpu_type`, joining each task to the launch it ran on to recover the
        GPU. Feeds the pre-launch estimate; grows more accurate as history
        accumulates. Excludes rows without both timestamps."""
        rows = self._execute(
            """SELECT t.started_at AS s, t.finished_at AS f
                 FROM tasks t
                 JOIN launches l ON t.instance_id = l.lambda_instance_id
                WHERE t.template = ?
                  AND l.launched_type = ?
                  AND t.status = 'succeeded'
                  AND t.started_at IS NOT NULL
                  AND t.finished_at IS NOT NULL""",
            (template, gpu_type),
        ).fetchall()
        out = []
        for r in rows:
            try:
                start = datetime.fromisoformat(r["s"])
                finish = datetime.fromisoformat(r["f"])
            except (TypeError, ValueError):
                continue
            secs = (finish - start).total_seconds()
            if secs >= 0:
                out.append(secs)
        return out

    def task_costs(self) -> dict[str, dict]:
        """Actual runtime and cost per FINISHED task, by task id.

        Cost is the task's wall time at the hourly rate of the launch its
        instance came from - the honest attribution on a shared instance
        (the box costs the same whether one job or three ran on it, so each
        job is charged for the time it held the GPU). Tasks on adopted
        instances have no launch row and therefore no cost: unknown stays
        unknown rather than guessed. Feeds the per-job cost readout that
        lets the user sanity-check the pre-launch estimates over time.

        A job whose machine ended first held it until then: it is closed some
        minutes later (dispatcher.NOT_LISTED_SECONDS)."""
        rows = self._execute(
            """SELECT t.id AS id, t.started_at AS s,
                      MIN(t.finished_at,
                          COALESCE(l.terminated_at, t.finished_at)) AS f,
                      l.hourly_rate_cents AS rate
                 FROM tasks t
            LEFT JOIN launches l ON t.instance_id = l.lambda_instance_id
                WHERE t.started_at IS NOT NULL
                  AND t.finished_at IS NOT NULL""",
        ).fetchall()
        out: dict[str, dict] = {}
        for r in rows:
            try:
                secs = (datetime.fromisoformat(r["f"])
                        - datetime.fromisoformat(r["s"])).total_seconds()
            except (TypeError, ValueError):
                continue
            if secs < 0:
                continue
            rate = r["rate"]
            out[r["id"]] = {
                "runtime_seconds": secs,
                "actual_cost_cents": (
                    round(secs / 3600.0 * rate) if rate is not None else None
                ),
            }
        return out

    def record_telemetry_sample(self, instance_id: str, *, gpu_name: str,
                                vram_used_mib: int | None,
                                vram_total_mib: int | None,
                                util_pct: int | None,
                                util_pct_mean: float | None = None,
                                gpu_count: int | None = None,
                                at: str | None = None) -> None:
        """Store one whole-box sample. Every metric is nullable: pass None for
        anything the instance did not report, never 0 (see the schema).

        `at` defaults to now and exists so a test can lay samples out along a
        timeline; same shape, and same reason, as create_launch's optional
        `created_at`. No production caller passes it.
        """
        self._execute(
            """INSERT INTO telemetry_samples
                   (instance_id, at, gpu_name, vram_used_mib,
                    vram_total_mib, util_pct, util_pct_mean, gpu_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (instance_id, at or utcnow(), gpu_name, vram_used_mib,
             vram_total_mib, util_pct, util_pct_mean, gpu_count),
        )

    def telemetry_summary(self, instance_id: str) -> dict:
        """Aggregate an instance's samples: sample count, PEAK vram used, the
        card's total vram, and average utilization. Peak (not average) vram is
        the OOM-relevant figure the right-size hint keys on.

        NOTE what the two per-sample columns mean on a multi-GPU box, because
        it decides what these aggregates mean:
          MAX(vram_used_mib)  the peak of the per-sample MAXIMA, i.e. the
                              busiest card at its busiest moment. That is the
                              OOM-relevant figure; a mean would hide the card
                              that actually filled up.
          AVG(util_pct)       the mean of the per-sample MAXIMA, so it reads
                              "how busy was the busiest card, on average".
                              Deliberately NOT the mean across cards: the
                              right-size hint keys on it, and a hint that
                              downsizes a box because seven of its eight GPUs
                              were quiet is exactly the OOM this refuses to
                              risk. Idle-spend accounting wants the opposite
                              and reads util_pct_mean instead - see
                              spend.idle_spend. The two never cross.
        """
        row = self._execute(
            """SELECT COUNT(*) AS n,
                      MAX(vram_used_mib) AS peak_used,
                      MAX(vram_total_mib) AS total,
                      AVG(util_pct) AS avg_util,
                      MAX(gpu_name) AS gpu_name,
                      MAX(gpu_count) AS gpus
                 FROM telemetry_samples WHERE instance_id = ?""",
            (instance_id,),
        ).fetchone()
        return {
            "sample_count": row["n"] or 0,
            "peak_vram_used_mib": row["peak_used"] or 0,
            "vram_total_mib": row["total"] or 0,
            "avg_util_pct": float(row["avg_util"] or 0.0),
            "gpu_name": row["gpu_name"] or "",
            # None (not 0) when no sample ever said - every row predates the
            # column, or every sample came from a source that omits it.
            "gpu_count": row["gpus"],
        }

    def last_watched_at(self) -> str | None:
        """When a backend on this database was last there and looking: its last
        reading of a machine, or its recorded stop, whichever is later. None
        when there is neither."""
        return self._execute(
            """SELECT MAX(at) FROM (
                 SELECT * FROM (SELECT at FROM telemetry_samples
                                ORDER BY id DESC LIMIT 1)
                 UNION ALL
                 SELECT * FROM (SELECT at FROM audit_log
                                WHERE action = 'backend_stopped'
                                ORDER BY id DESC LIMIT 1))""").fetchone()[0]

    def telemetry_samples_between(self, instance_id: str, start_iso: str,
                                  end_iso: str) -> list[dict]:
        """Every sample for one instance inside one window, oldest first.

        Windowed rather than "all of it" because idle-spend accounting only
        ever asks about a launch's own lifetime, and telemetry_samples grows
        without bound. The (instance_id, at) composite index serves exactly
        this shape.
        """
        rows = self._execute(
            """SELECT at, util_pct, util_pct_mean, gpu_count
                 FROM telemetry_samples
                WHERE instance_id = ? AND at >= ? AND at <= ?
                ORDER BY at""",
            (instance_id, start_iso, end_iso),
        ).fetchall()
        return [dict(r) for r in rows]

    def peak_util_since(self, instance_id: str, since_iso: str) -> dict:
        """Busiest GPU sample in a window, and HOW MANY samples there were.

        The count is not decoration. "No samples" and "samples, all zero"
        are opposite findings — one is no evidence, the other is evidence of
        no work — and the idle sweep must act on them differently. Collapsing
        them into a bare peak of 0 would recreate, inside the fix, the exact
        inference the fix exists to remove.

        MAX and not the mean: one busy card out of eight is a box doing work.
        (util_pct is already the per-sample max across cards; util_pct_mean
        is the idle-SPEND figure, where under-reporting busyness would be the
        unsafe direction. Here it is the reverse.)
        """
        row = self._execute(
            """SELECT COUNT(util_pct) AS samples, MAX(util_pct) AS peak
                 FROM telemetry_samples
                WHERE instance_id = ? AND at >= ? AND util_pct IS NOT NULL""",
            (instance_id, since_iso),
        ).fetchone()
        return {"samples": row["samples"] or 0, "peak": row["peak"]}

    def latest_telemetry(self, instance_ids: list[str]) -> dict[str, dict]:
        """The most recent GPU sample for each of these instances, keyed by id.

        ONE query for the whole fleet, not one per box: this feeds a view that
        polls, and the N+1 version would put a query per instance behind every
        tick. The `(instance_id, at)` index serves it as a seek per id.

        Uses SQLite's documented bare-column-with-MAX form: when MAX() is the
        aggregate, the other selected columns come from the row that produced
        it. That is a real guarantee in SQLite, not an accident of ordering.

        An instance with no samples is simply ABSENT from the result, never a
        row of zeroes. A caller must be able to tell "never measured" from
        "measured, and idle" - the whole point of the sampling in the first
        place - and `at` rides along so a caller can also tell a fresh reading
        from a stale one rather than presenting old numbers as current.
        """
        if not instance_ids:
            return {}
        marks = ",".join("?" for _ in instance_ids)
        rows = self._execute(
            f"""SELECT instance_id, MAX(at) AS at, gpu_name, vram_used_mib,
                       vram_total_mib, util_pct, util_pct_mean, gpu_count
                  FROM telemetry_samples
                 WHERE instance_id IN ({marks})
                 GROUP BY instance_id""",
            tuple(instance_ids),
        ).fetchall()
        return {r["instance_id"]: dict(r) for r in rows}

    # -- detached commands (Phase 95) ---------------------------------------

    def create_detached(self, *, handle: str, instance_id: str, command: str,
                        note: str, created_by: str | None, pid: int,
                        keeps_awake: bool = True) -> None:
        self._execute(
            """INSERT INTO detached_commands
                   (handle, instance_id, command, note, created_by,
                    started_at, pid, keeps_awake)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (handle, instance_id, command, note, created_by, utcnow(), pid,
             int(keeps_awake)),
        )

    def finish_detached(self, handle: str, exit_code: int | None,
                        reason: str | None = None) -> None:
        """Settle a handle. exit_code None means VANISHED - it ended and how
        is not knowable. Idempotent-by-guard: the first settle wins, so a
        late probe cannot overwrite a recorded exit with a vanish."""
        self._execute(
            """UPDATE detached_commands
                  SET exit_code = ?, exited_at = ?, reason = ?
                WHERE handle = ? AND exited_at IS NULL""",
            (exit_code, utcnow(), reason, handle),
        )

    def open_detached(self, instance_id: str, *, every: bool = False) -> list[dict]:
        """Handles on this instance that have not settled and count as
        evidence of work; with `every` also the others (see keeps_awake),
        which the telemetry loop asks about too."""
        rows = self._execute(
            """SELECT * FROM detached_commands
                WHERE instance_id = ? AND exited_at IS NULL
                  AND (keeps_awake OR ?)
                ORDER BY started_at""",
            (instance_id, every),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_detached(self, handle: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM detached_commands WHERE handle = ?", (handle,)
        ).fetchone()
        return dict(row) if row else None

    def find_detached_by_note(self, note: str) -> dict | None:
        """The detached row carrying exactly this note, settled or not.

        The launch-bootstrap sweep's exactly-once check (Phase 104), which
        is why it deliberately does NOT filter on exited_at: a bootstrap
        that has already run and exited must stop the sweep just as firmly
        as one still running, or every finished bootstrap would restart on
        the next tick. Oldest first so a duplicate left by the create-row
        crash window resolves to the original rather than flapping.
        """
        row = self._execute(
            """SELECT * FROM detached_commands WHERE note = ?
                ORDER BY started_at LIMIT 1""",
            (note,),
        ).fetchone()
        return dict(row) if row else None

    def launch_scripts(self) -> dict[str, dict]:
        """{note: how it stands} for the setup scripts of all launches, without
        what they say. The oldest row counts, as in find_detached_by_note."""
        rows = self._execute(
            """SELECT note, handle, exit_code, exited_at, reason
                 FROM detached_commands WHERE note LIKE 'bootstrap:%'
                ORDER BY started_at DESC""").fetchall()
        return {row["note"]: dict(row) for row in rows}

    def list_detached(self, instance_id: str, limit: int = 20) -> list[dict]:
        rows = self._execute(
            """SELECT * FROM detached_commands WHERE instance_id = ?
                ORDER BY started_at DESC LIMIT ?""",
            (instance_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- registered endpoints (Phase 99) ------------------------------------

    def register_endpoint(self, *, instance_id: str, port: int,
                          model_id: str, note: str,
                          created_by: str | None) -> None:
        """Upsert: re-registering a port updates the model id and note,
        because restarting a server on the same port is the normal case.

        created_at restarts too (Phase 114): it is when THIS server was
        announced, and the idle sweep's loading grace for a registration
        counts from it - a restart re-announced hours later must get a
        fresh window to load, not inherit an expired one."""
        self._execute(
            """INSERT INTO registered_endpoints
                   (instance_id, port, model_id, note, created_by, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(instance_id, port) DO UPDATE SET
                   model_id = excluded.model_id,
                   note = excluded.note,
                   created_by = excluded.created_by,
                   created_at = excluded.created_at""",
            (instance_id, port, model_id, note, created_by, utcnow()),
        )

    def add_model_server(self, name: str, base_url: str, created_by: str | None) -> bool:
        """False when there is one by this name."""
        return self._execute(
            """INSERT INTO model_servers (name, base_url, created_by, created_at)
               VALUES (?, ?, ?, ?) ON CONFLICT(name) DO NOTHING""",
            (name, base_url, created_by, utcnow())).rowcount > 0

    def list_model_servers(self) -> list[dict]:
        return [dict(r) for r in self._execute(
            "SELECT * FROM model_servers ORDER BY created_at, name").fetchall()]

    def delete_model_server(self, name: str) -> bool:
        return self._execute(
            "DELETE FROM model_servers WHERE name = ?", (name,)).rowcount > 0

    # -- models on this computer (Phase 583) --

    def save_local_runner(self, row: dict) -> None:
        self._execute(
            """INSERT OR REPLACE INTO local_runners
                   (id, engine, model, served_model, port, context_length, started_at,
                    pid, process_began, no_thinking)
               VALUES (:id, :engine, :model, :served_model, :port, :context_length,
                       :started_at, :pid, :process_began, :no_thinking)""", row)

    def list_local_runners(self) -> list[dict]:
        return [dict(r) for r in self._execute(
            "SELECT * FROM local_runners ORDER BY started_at, id").fetchall()]

    def local_runner_process(self, runner_id: str, pid: int | None,
                             began: str | None) -> None:
        self._execute("UPDATE local_runners SET pid = ?, process_began = ? WHERE id = ?",
                      (pid, began, runner_id))

    def delete_local_runner(self, runner_id: str) -> None:
        self._execute("DELETE FROM local_runners WHERE id = ?", (runner_id,))

    def list_registered_endpoints(self,
                                  instance_id: str | None = None) -> list[dict]:
        if instance_id is None:
            rows = self._execute(
                "SELECT * FROM registered_endpoints ORDER BY created_at"
            ).fetchall()
        else:
            rows = self._execute(
                """SELECT * FROM registered_endpoints
                    WHERE instance_id = ? ORDER BY created_at""",
                (instance_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_registered_endpoint(self, instance_id: str,
                                   port: int) -> bool:
        cur = self._execute(
            """DELETE FROM registered_endpoints
                WHERE instance_id = ? AND port = ?""",
            (instance_id, port),
        )
        return cur.rowcount > 0

    def delete_endpoints_for_instance(self, instance_id: str) -> int:
        """A terminated box's endpoints die with it - a registration that
        outlives its instance would be a route to nowhere that still looks
        like a served model."""
        cur = self._execute(
            "DELETE FROM registered_endpoints WHERE instance_id = ?",
            (instance_id,),
        )
        return cur.rowcount

    # -- declared scratch caches -------------------------------------------

    def declare_scratch_cache(self, instance_id: str, path: str,
                              task_id: str) -> None:
        """Record that `path` on this instance's scratch disk is a cache a
        template declared re-downloadable. The first declaration is kept:
        a second server using the same directory changes nothing."""
        self._execute(
            """INSERT OR IGNORE INTO scratch_caches
                   (instance_id, path, task_id, declared_at)
               VALUES (?, ?, ?, ?)""",
            (instance_id, path, task_id, utcnow()),
        )

    def scratch_caches(self, instance_id: str) -> list[str]:
        """The declared cache directories on one instance, oldest first."""
        rows = self._execute(
            """SELECT path FROM scratch_caches
                WHERE instance_id = ? ORDER BY declared_at, path""",
            (instance_id,),
        ).fetchall()
        return [r["path"] for r in rows]

    def forget_scratch_caches(self, instance_id: str) -> int:
        """A terminated box's declarations die with it. An instance id can
        come back (a GCP instance is known by its name), and a declaration
        left over from the old box would exempt files on the new one."""
        cur = self._execute(
            "DELETE FROM scratch_caches WHERE instance_id = ?",
            (instance_id,),
        )
        return cur.rowcount

    # -- volumes (Phase 112): Manifold's private facts about a GCP disk ----

    def ask_for_volume(self, *, name: str, zone: str, size_gb: int) -> None:
        """Remember that Google is about to be asked for this disk."""
        self._execute(
            """INSERT OR REPLACE INTO volumes_asked (name, zone, size_gb, asked_at)
               VALUES (?, ?, ?, ?)""", (name, zone, size_gb, utcnow()))

    def asked_volumes(self) -> dict[str, dict]:
        rows = self._execute("SELECT * FROM volumes_asked").fetchall()
        return {r["name"]: dict(r) for r in rows}

    def forget_asked_volume(self, name: str) -> None:
        self._execute("DELETE FROM volumes_asked WHERE name = ?", (name,))

    def create_volume(self, *, name: str, zone: str, size_gb: int) -> dict:
        """Record a volume Manifold just created at Google.

        formatted_at stays NULL: this row exists from the moment the disk
        does, and NULL is the permission slip for exactly one mkfs later.
        """
        self._execute(
            """INSERT INTO volumes (name, zone, size_gb, created_at)
               VALUES (?, ?, ?, ?)""",
            (name, zone, size_gb, utcnow()),
        )
        return self.get_volume(name)

    def get_volume(self, name: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM volumes WHERE name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def list_volumes(self) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM volumes ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_volume_formatted(self, name: str, fstype: str) -> bool:
        """Claim the ONE format this volume will ever get. False = taken.

        Written BEFORE mkfs is issued, never after, and conditional on
        formatted_at still being NULL so the claim is atomic. A caller that
        gets False must not run mkfs: somebody else already did, and a
        second one would destroy whatever the first wrote.
        """
        cur = self._execute(
            """UPDATE volumes SET formatted_at = ?, fstype = ?
                WHERE name = ? AND formatted_at IS NULL""",
            (utcnow(), fstype, name),
        )
        return cur.rowcount > 0

    def record_volume_use(self, name: str, used_bytes: int) -> None:
        self._execute("UPDATE volumes SET used_bytes = ?, used_at = ? WHERE name = ?",
                      (used_bytes, utcnow(), name))

    def last_machine_with_volume(self, name: str) -> str | None:
        """When a machine was last seen having this volume, from the time on
        that the volume was made. None: no launch with it became a machine."""
        return self._execute(
            """SELECT MAX(COALESCE(l.terminated_at, l.last_seen_at, l.active_at))
                 FROM launches l JOIN volumes v ON v.name = l.filesystem
                WHERE v.name = ? AND l.provider = 'gcp'
                  AND l.active_at IS NOT NULL AND l.created_at >= v.created_at""",
            (name,)).fetchone()[0]

    def delete_volume(self, name: str) -> bool:
        cur = self._execute("DELETE FROM volumes WHERE name = ?", (name,))
        return cur.rowcount > 0

    # -- copies of ended machines (Phase 157) ------------------------------

    def record_saved_copies(self, filesystem: str, size_bytes: int) -> None:
        self._execute(
            """INSERT OR REPLACE INTO saved_copies (filesystem, size_bytes, measured_at)
               VALUES (?, ?, ?)""", (filesystem, size_bytes, utcnow()))

    def saved_copies(self) -> dict[str, dict]:
        """{filesystem: {"size_bytes", "measured_at"}}, those ever measured."""
        rows = self._execute("SELECT * FROM saved_copies").fetchall()
        return {r["filesystem"]: {"size_bytes": r["size_bytes"],
                                  "measured_at": r["measured_at"]} for r in rows}

    def forget_saved_copies(self, filesystem: str) -> None:
        self._execute("DELETE FROM saved_copies WHERE filesystem = ?", (filesystem,))

    # -- research keys (Phase 100): metadata only, never values ------------

    def upsert_research_key_meta(self, *, name: str, note: str,
                                 created_by: str | None,
                                 replaced: bool) -> None:
        """Annotation for a key that was just set. A replace keeps the
        original provenance (who FIRST deposited it) and stamps updated_at;
        a create records the depositor. Values never come through here."""
        if replaced:
            self._execute(
                """UPDATE research_keys SET note = ?, updated_at = ?
                    WHERE name = ?""",
                (note, utcnow(), name),
            )
            if self._execute("SELECT 1 FROM research_keys WHERE name = ?",
                             (name,)).fetchone():
                return
        self._execute(
            """INSERT INTO research_keys
                   (name, note, created_by, created_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                   note = excluded.note, updated_at = excluded.created_at""",
            (name, note, created_by, utcnow()),
        )

    def list_research_key_meta(self) -> dict[str, dict]:
        rows = self._execute("SELECT * FROM research_keys").fetchall()
        return {r["name"]: dict(r) for r in rows}

    def touch_research_key(self, name: str, used_by: str | None) -> None:
        self._execute(
            """UPDATE research_keys SET last_used_at = ?, last_used_by = ?
                WHERE name = ?""",
            (utcnow(), used_by, name),
        )

    def delete_research_key_meta(self, name: str) -> None:
        self._execute("DELETE FROM research_keys WHERE name = ?", (name,))

    def asked_once(self, name: str) -> dict | None:
        row = self._execute(
            "SELECT status, answer FROM asked_once WHERE name = ?", (name,)).fetchone()
        return None if row is None else dict(row)

    def ask_once(self, name: str) -> None:
        a_day_ago = datetime.now(timezone.utc) - timedelta(days=1)
        self._execute("DELETE FROM asked_once WHERE at < ?", (a_day_ago.isoformat(),))
        self._execute("INSERT INTO asked_once (name, at) VALUES (?, ?)", (name, utcnow()))

    def answer_once(self, name: str, status: int, answer: str) -> None:
        self._execute("UPDATE asked_once SET status = ?, answer = ? WHERE name = ?",
                      (status, answer, name))

    def prune_telemetry(self, before_iso: str) -> int:
        """Delete samples older than the cutoff; returns how many went.

        Only telemetry. audit_log is deliberately never pruned - it is the
        forensic record, and reconstructing one night of terminations
        depended on rows nobody knew they would need.
        """
        cur = self._execute(
            "DELETE FROM telemetry_samples WHERE at < ?", (before_iso,))
        return cur.rowcount

    def find_launch_by_instance(self, lambda_instance_id: str) -> dict | None:
        """The NEWEST launch row that has this instance id, whatever its
        status. Usually the only one: Lambda and Shadeform never issue an
        id twice. On GCP the id is the instance name, which can be used
        again once its instance is deleted, so several rows can carry it
        and the newest is the one a machine of that name belongs to now.
        created_at has one-second resolution, so rows made in the same
        second are told apart by insertion order (rowid)."""
        row = self._execute(
            """SELECT * FROM launches WHERE lambda_instance_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (lambda_instance_id,),
        ).fetchone()
        return self._launch_dict(row) if row else None

    # -- audit log -----------------------------------------------------------

    # -- api principals (Phase 79) ---------------------------------------------

    def create_principal(self, *, name: str, token_hash: str,
                         created_by: str, role: str = "operator",
                         max_hourly_spend_usd: float | None = None) -> str:
        pid = uuid.uuid4().hex[:12]
        self._execute(
            """INSERT INTO api_principals
               (id, name, token_hash, created_at, created_by, role,
                max_hourly_spend_usd)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (pid, name, token_hash, utcnow(), created_by, role,
             max_hourly_spend_usd),
        )
        return pid

    def principal_by_hash(self, token_hash: str) -> dict | None:
        """The principal a presented token resolves to, or None. The caller
        hashes; this table never sees a token value."""
        row = self._execute(
            "SELECT * FROM api_principals WHERE token_hash = ?", (token_hash,)
        ).fetchone()
        return dict(row) if row else None

    def principal_by_name(self, name: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM api_principals WHERE name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def list_principals(self) -> list[dict]:
        """All principals WITHOUT their hashes: this feeds the API, and a
        hash is still an offline-crackable fingerprint of a secret."""
        rows = self._execute(
            """SELECT id, name, role, created_at, created_by, last_used_at,
                      revoked_at, max_hourly_spend_usd
                 FROM api_principals ORDER BY created_at, id"""
        ).fetchall()
        return [dict(r) for r in rows]

    def touch_principal(self, name: str) -> None:
        self._execute(
            "UPDATE api_principals SET last_used_at = ? WHERE name = ?",
            (utcnow(), name),
        )

    def revoke_principal(self, name: str) -> None:
        """Revoke, never delete: created_by columns across the database
        point at this name, and history outlives credentials."""
        self._execute(
            """UPDATE api_principals SET revoked_at = ?
                WHERE name = ? AND revoked_at IS NULL""",
            (utcnow(), name),
        )

    def record_audit(self, actor: str, action: str, detail: str = "") -> None:
        """One line of the log that is never pruned and that every viewer reads.
        A key that stood in a command does not go into it (Phase 412)."""
        self._execute(
            "INSERT INTO audit_log (at, actor, action, detail) VALUES (?, ?, ?, ?)",
            (utcnow(), actor, action, without_known_keys(detail)),
        )

    def note(self, actor: str, action: str, detail: str = "") -> None:
        """record_audit for work that goes on when it cannot be written down:
        a full disk must not keep a machine running. The log says it then."""
        try:
            self.record_audit(actor, action, detail)
        except sqlite3.Error as exc:
            logger.warning("not in the audit log (%s): %s %s %s",
                           exc, actor, action, detail)

    # What an agent did, or a job sent for one; and what Manifold did by itself.
    # A person's own actions are in neither.
    _AUDIT_KINDS = {
        "agent": "(actor IN ('mcp', 'autopilot', 'harness') OR action = 'task_dispatch')",
        "system": "(actor = 'backend' AND action != 'task_dispatch')",
    }

    def list_audit(self, actor: str | None = None, limit: int = 200, *,
                   kind: str | None = None, before: int | None = None,
                   text: str = "") -> list[dict]:
        """The newest rows first; `before` leaves out that row's id and all after
        it. `text` stands in the row, or in what the page shows for it: its
        action in words, or the name of a machine whose id is in it."""
        where, values = ["1"], []
        if actor:
            where.append("actor = ?")
            values.append(actor)
        if kind is not None:
            where.append(self._AUDIT_KINDS[kind])
        if before is not None:
            where.append("id < ?")
            values.append(before)
        if text:
            like = "%" + re.sub(r"([\\%_])", r"\\\1", text) + "%"
            called = [machine for machine, name in self._machines_called().items()
                      if text.lower() in name.lower()]
            columns = ("detail", "actor", "action", "replace(action, '_', ' ')")
            where.append("(" + " OR ".join(
                [f"{column} LIKE ? ESCAPE '\\'" for column in columns]
                + ["action IN (SELECT value FROM json_each(?))",
                   "actor IN (SELECT value FROM json_each(?))",
                   "EXISTS (SELECT 1 FROM json_each(?)"
                   " WHERE instr(audit_log.detail, value))"]) + ")")
            values += [like] * len(columns) + [json.dumps(found) for found in (
                audit_words.meant(text, audit_words.ACTIONS),
                audit_words.meant(text, audit_words.ACTORS), called)]
        rows = self._execute(
            f"SELECT * FROM audit_log WHERE {' AND '.join(where)} "
            f"ORDER BY id DESC LIMIT ?", (*values, limit)).fetchall()
        return [dict(r) for r in rows]

    def _machines_called(self) -> dict[str, str]:
        """Each machine that somebody or Manifold gave a name, also the ended."""
        named = self._execute(
            "SELECT lambda_instance_id AS id, name FROM launches"
            " WHERE name IS NOT NULL AND lambda_instance_id IS NOT NULL").fetchall()
        return {r["id"]: r["name"] for r in named} | self.instance_names()

    def machines_in(self, texts: list[str]) -> list[list[str]]:
        """What the machines are called whose ids stand in each of these texts.
        At Google the id is the name; one like "training" may be just a word."""
        ids = {r["id"] for r in self._execute(
            "SELECT lambda_instance_id AS id FROM launches"
            " WHERE lambda_instance_id IS NOT NULL").fetchall()} | set(self.instance_names())
        found = [sorted(ids.intersection(re.findall(r"[\w-]*\d[\w-]*", text)), key=text.find)
                 for text in texts]
        called = {i: self.machine_name(i) for i in set().union(*found)}
        return [[called[i] for i in row] for row in found]

    # -- tasks -----------------------------------------------------------------

    def create_task(self, *, template: str, parameters: dict,
                    auto_manage: bool = False, gpu_type: str | None = None,
                    region: str | None = None,
                    filesystem: str | None = None,
                    target_instance_id: str | None = None,
                    depends_on: list[str] | None = None,
                    created_by: str | None = None,
                    capsule_snapshot: dict | None = None,
                    parent_capsule_id: str | None = None,
                    provider: str | None = None,
                    target_launch_id: str | None = None,
                    for_session: str | None = None,
                    exact_type: bool = False,
                    stop_server: bool = False,
                    files: list[dict] | None = None,
                    copy_results: bool = False,
                    task_id: str | None = None,
                    created_at: str | None = None) -> str:
        """`task_id` and `created_at` are for the demo's invented history
        (mock_seed.py); every real job gets a fresh id and the clock."""
        task_id = task_id or uuid.uuid4().hex[:12]
        capsule_id = f"cap_{uuid.uuid4().hex[:12]}" if capsule_snapshot else None
        created_at = created_at or utcnow()
        # Auto-managed jobs start in lifecycle 'queued' with a first event
        # stamp; manual jobs leave lifecycle NULL (the field is unused for
        # them, so the dispatcher and UI treat them exactly as before).
        lifecycle = "queued" if auto_manage else None
        events = json.dumps({"queued": created_at}) if auto_manage else None
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """INSERT INTO tasks
                       (id, created_at, template, parameters, status,
                        auto_manage, gpu_type, region, filesystem,
                        lifecycle, lifecycle_events, target_instance_id,
                        depends_on, created_by, capsule_id, provider,
                        target_launch_id, for_session, exact_type, stop_server,
                        files, results)
                       VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                               ?, ?)""",
                    (task_id, created_at, template, json.dumps(parameters),
                     1 if auto_manage else 0, gpu_type, region, filesystem,
                     lifecycle, events, target_instance_id,
                     json.dumps(depends_on) if depends_on else None,
                     created_by, capsule_id,
                     provider if auto_manage else None,
                     None if auto_manage else target_launch_id, for_session,
                     1 if exact_type else 0, 1 if stop_server else 0,
                     json.dumps(files) if files else None,
                     json.dumps({"state": "wanted"}) if copy_results else None),
                )
                if capsule_snapshot is not None:
                    from .run_capsules import canonical_json, capsule_sha256
                    payload = canonical_json(capsule_snapshot)
                    rendered_hash = capsule_snapshot["template"]["rendered_sha256"]
                    self._conn.execute(
                        """INSERT INTO run_capsules
                           (id, task_id, parent_capsule_id, created_at,
                            template_name, template_sha256, snapshot_json,
                            capsule_sha256)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (capsule_id, task_id, parent_capsule_id, created_at,
                         template, rendered_hash, payload,
                         capsule_sha256(
                             task_id=task_id,
                             parent_capsule_id=parent_capsule_id,
                             created_at=created_at,
                             template_name=template,
                             snapshot=capsule_snapshot,
                         )),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return task_id

    @staticmethod
    def new_task_ids(count: int) -> list[tuple[str, str]]:
        """(task id, capsule id) pairs for tasks not written yet, in the
        formats create_task uses. A cluster group needs every member's ids
        BEFORE any row exists: each member's capsule names its siblings,
        and a capsule is immutable once written."""
        return [(uuid.uuid4().hex[:12], f"cap_{uuid.uuid4().hex[:12]}")
                for _ in range(count)]

    def create_task_group(self, members: list[dict]) -> list[str]:
        """Write every member of a cluster group, task and capsule, in ONE
        transaction (Phase 118): all of them or none.

        Each entry carries task_id and capsule_id (from new_task_ids),
        template, parameters, target_instance_id, created_by,
        capsule_snapshot, group_id, group_rank and group_role. A group with
        a member missing could never run (a head waits for workers that do
        not exist), so a failure halfway must leave nothing behind."""
        created_at = utcnow()
        from .run_capsules import canonical_json, capsule_sha256
        ids = []
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                for m in members:
                    snapshot = m["capsule_snapshot"]
                    self._conn.execute(
                        """INSERT INTO tasks
                           (id, created_at, template, parameters, status,
                            auto_manage, target_instance_id, created_by,
                            capsule_id, group_id, group_rank, group_role)
                           VALUES (?, ?, ?, ?, 'queued', 0, ?, ?, ?, ?, ?,
                                   ?)""",
                        (m["task_id"], created_at, m["template"],
                         json.dumps(m["parameters"]),
                         m["target_instance_id"], m.get("created_by"),
                         m["capsule_id"], m["group_id"], m["group_rank"],
                         m["group_role"]))
                    self._conn.execute(
                        """INSERT INTO run_capsules
                           (id, task_id, parent_capsule_id, created_at,
                            template_name, template_sha256, snapshot_json,
                            capsule_sha256)
                           VALUES (?, ?, NULL, ?, ?, ?, ?, ?)""",
                        (m["capsule_id"], m["task_id"], created_at,
                         m["template"],
                         snapshot["template"]["rendered_sha256"],
                         canonical_json(snapshot),
                         capsule_sha256(
                             task_id=m["task_id"], parent_capsule_id=None,
                             created_at=created_at,
                             template_name=m["template"],
                             snapshot=snapshot)))
                    ids.append(m["task_id"])
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        return ids

    def group_tasks(self, group_id: str) -> list[dict]:
        """Every member of a cluster group, rank order."""
        rows = self._execute(
            "SELECT * FROM tasks WHERE group_id = ? ORDER BY group_rank, id",
            (group_id,)).fetchall()
        return [self._task_row(r) for r in rows]

    def set_task_parameters(self, task_id: str, parameters: dict) -> None:
        """What a job is really started with, when that is not what was asked for
        (Phase 403). Its log says so."""
        self._execute("UPDATE tasks SET parameters = ? WHERE id = ?",
                      (json.dumps(parameters), task_id))

    def set_task_storage_mode(self, task_id: str, mode: str) -> None:
        """Record where a dispatched task's files went (Phase 114)."""
        if mode not in ("persistent", "ephemeral_cache", "scratch"):
            raise ValueError(f"unknown storage mode {mode!r}")
        self._execute("UPDATE tasks SET storage_mode = ? WHERE id = ?",
                      (mode, task_id))

    def update_task(self, task_id: str, **fields: Any) -> None:
        allowed = {"status", "instance_id", "started_at", "finished_at",
                   "exit_code", "error", "output_paths", "files", "results"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown task fields: {unknown}")
        for name in ("output_paths", "files", "results"):
            if name in fields and not isinstance(fields[name], str):
                fields[name] = json.dumps(fields[name])
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(
            f"UPDATE tasks SET {cols} WHERE id = ?", (*fields.values(), task_id)
        )

    # Auto-manage lifecycle states that still hold the single-instance slot
    # (the job is mid-flight). 'queued' is not-yet-started; the terminal
    # states (done/failed/cancelled) release the slot.
    # In-flight states that actually have an instance attached (excludes
    # 'waiting', which is pre-launch). Used to find instances an auto-managed
    # job owns.
    _OWNING_LIFECYCLE = ("launching", "ready", "running",
                         "syncing", "terminating")

    def set_task_lifecycle(self, task_id: str, lifecycle: str, *,
                           detail: str | None = None,
                           launch_id: str | None = None,
                           stamp: bool = True) -> None:
        """Move an auto-managed task to a new lifecycle state.

        Records a single timestamp per state in lifecycle_events (stamp=False
        updates only the detail, e.g. re-describing a blocked termination
        without re-stamping). Optionally attaches the launch this job created.
        """
        row = self._execute(
            "SELECT lifecycle_events FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        events = json.loads(row["lifecycle_events"]) if row and row["lifecycle_events"] else {}
        if stamp and lifecycle not in events:
            events[lifecycle] = utcnow()
        fields: dict[str, Any] = {
            "lifecycle": lifecycle,
            "lifecycle_events": json.dumps(events),
        }
        if detail is not None:
            fields["lifecycle_detail"] = detail
        if launch_id is not None:
            fields["launch_id"] = launch_id
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(
            f"UPDATE tasks SET {cols} WHERE id = ?", (*fields.values(), task_id)
        )

    @staticmethod
    def _task_row(row: sqlite3.Row) -> dict:
        task = dict(row)
        task["parameters"] = json.loads(task["parameters"])
        task["output_paths"] = json.loads(task["output_paths"] or "[]")
        if (task["exit_code"] or 0) < 0:
            # The dispatcher ends a job with -1 when there is no exit code: it
            # never started, or nobody saw how it ended. That is no number that
            # a program gave (Phase 553); `error` says what happened.
            task["exit_code"] = None
        task["auto_manage"] = bool(task.get("auto_manage"))
        task["stop_server"] = bool(task.get("stop_server"))
        for name in ("files", "results"):       # absent when there are none
            if (said := task.pop(name, None)):
                task[name] = json.loads(said)
        task["depends_on"] = json.loads(task["depends_on"]) if task.get("depends_on") else []
        events = json.loads(task["lifecycle_events"]) if task.get("lifecycle_events") else {}
        task["lifecycle_events"] = events
        # Launch-to-ready instrumentation: how long from kicking off the
        # launch to a connected, ready-to-run GPU. The zero-waste headline
        # number, surfaced on the job card.
        task["launch_to_ready_seconds"] = _interval(
            events.get("launching"), events.get("ready"))
        return task

    def tasks_with_results_to_copy(self) -> list[dict]:
        """The jobs that ended and whose results somebody waits for."""
        marks = ", ".join("?" for _ in self.FINISHED_STATUSES)
        return [task for row in self._execute(
                    f"SELECT * FROM tasks WHERE results IS NOT NULL AND status IN ({marks})",
                    self.FINISHED_STATUSES).fetchall()
                if (task := self._task_row(row))["results"]["state"] in ("wanted", "copying")]

    def job_file_ids(self) -> tuple[set[str], set[str]]:
        """(needed, over): the kept files of the jobs that are queued or
        running, and those of the jobs that are not any more."""
        needed, over = set(), set()
        for row in self._execute(
                "SELECT status, files FROM tasks WHERE files IS NOT NULL").fetchall():
            waits = row["status"] in ("queued", "running")
            (needed if waits else over).update(
                f["id"] for f in json.loads(row["files"]) if "id" in f)
        return needed, over

    def get_task(self, task_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return self._task_row(row) if row else None

    def jobs_by_machine(self) -> dict[str, list[dict]]:
        """What runs on each machine and what waits for exactly that one, oldest
        first: {instance id: [{"id", "template", "status"}]}."""
        jobs: dict[str, list[dict]] = {}
        for row in self._execute(
            """SELECT id, template, status,
                      COALESCE(NULLIF(instance_id, ''), target_instance_id) AS machine
               FROM tasks WHERE status IN ('running', 'queued')
               ORDER BY created_at, rowid""").fetchall():
            job = dict(row)
            if machine := job.pop("machine"):
                jobs.setdefault(machine, []).append(job)
        return jobs

    def unfinished_tasks(self) -> list[dict]:
        return [self._task_row(row) for row in self._execute(
            "SELECT * FROM tasks WHERE status IN ('running', 'queued')").fetchall()]

    def list_tasks(self) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM tasks ORDER BY created_at DESC, id"
        ).fetchall()
        return [self._task_row(r) for r in rows]

    # -- immutable run capsules ----------------------------------------------

    @staticmethod
    def _capsule_row(row: sqlite3.Row, result: sqlite3.Row | None) -> dict:
        from .run_capsules import capsule_sha256, canonical_json, sha256_text

        raw = dict(row)
        snapshot = json.loads(raw.pop("snapshot_json"))
        capsule = {
            **raw,
            "snapshot": snapshot,
            "integrity_verified": (
                capsule_sha256(
                    task_id=raw["task_id"],
                    parent_capsule_id=raw["parent_capsule_id"],
                    created_at=raw["created_at"],
                    template_name=raw["template_name"],
                    snapshot=snapshot,
                ) == raw["capsule_sha256"]
            ),
            "result": None,
            "result_sha256": None,
            "result_integrity_verified": None,
            "result_recorded_at": None,
        }
        if result:
            result_raw = dict(result)
            payload = json.loads(result_raw["result_json"])
            capsule.update({
                "result": payload,
                "result_sha256": result_raw["result_sha256"],
                "result_integrity_verified": (
                    sha256_text(canonical_json(payload))
                    == result_raw["result_sha256"]
                ),
                "result_recorded_at": result_raw["recorded_at"],
            })
        return capsule

    def get_run_capsule(self, capsule_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM run_capsules WHERE id = ?", (capsule_id,)
        ).fetchone()
        if not row:
            return None
        result = self._execute(
            "SELECT * FROM run_capsule_results WHERE capsule_id = ?",
            (capsule_id,),
        ).fetchone()
        capsule = self._capsule_row(row, result)
        # Not part of either hashed record: whether the mutable task row is
        # still there. A capsule with no result and no task can never
        # settle, and a reader must be able to tell that from "not yet".
        capsule["task_present"] = self.get_task(row["task_id"]) is not None
        # The capsule list shows status, runtime and cost from a small
        # copy that result_sha256 does not cover (see the schema). This
        # is where that copy is checked against the record it was taken
        # from. None while there is no result to compare it with.
        capsule["summary_matches_result"] = None
        if isinstance(capsule["result"], dict):
            summary = self._execute(
                "SELECT status, runtime_seconds, actual_cost_cents "
                "FROM run_capsule_result_summaries WHERE capsule_id = ?",
                (capsule_id,),
            ).fetchone()
            capsule["summary_matches_result"] = (
                summary is not None
                and tuple(summary) == self._result_summary(capsule["result"]))
        return capsule

    def get_run_capsule_for_task(self, task_id: str) -> dict | None:
        row = self._execute(
            "SELECT id FROM run_capsules WHERE task_id = ?", (task_id,)
        ).fetchone()
        return self.get_run_capsule(row["id"]) if row else None

    def count_run_capsules(self, group_id: str | None = None) -> int:
        """How many capsules list_run_capsules would have without a limit."""
        where = "" if group_id is None else \
            "WHERE json_extract(snapshot_json, '$.group.group_id') = ?"
        return self._execute(f"SELECT COUNT(*) FROM run_capsules {where}",
                             () if group_id is None else (group_id,)).fetchone()[0]

    def list_run_capsules(self, limit: int = 100,
                          group_id: str | None = None) -> list[dict]:
        """The capsule archive, newest first. Polled every 5 s by the Jobs
        page, so it reads only small rows: the submission snapshot and the
        result SUMMARY. It never reads run_capsule_results, whose
        result_json holds each run's whole log.

        That is also why a row carries no result_integrity_verified:
        checking a result against its hash means reading all of it. The
        detail view (get_run_capsule) does that for one capsule, and says
        whether the summary shown here still agrees with the record.

        group_id (Phase 118) keeps only the members of one cluster group,
        read from the capsule's own frozen group block, so the members stay
        linked after their task rows are cleared from history.
        """
        where, params = "", [max(1, min(limit, 500))]
        if group_id is not None:
            where = "WHERE json_extract(c.snapshot_json, '$.group.group_id') = ?"
            params.insert(0, group_id)
        rows = self._execute(
            f"""SELECT c.*, s.recorded_at, s.status AS result_status,
                      s.runtime_seconds, s.actual_cost_cents,
                      t.status AS task_status,
                      CASE WHEN t.id IS NULL THEN 0 ELSE 1 END AS task_present
                 FROM run_capsules c
            LEFT JOIN run_capsule_result_summaries s ON s.capsule_id = c.id
            LEFT JOIN tasks t ON t.id = c.task_id
                {where}
                ORDER BY c.created_at DESC, c.id DESC LIMIT ?""",
            tuple(params),
        ).fetchall()
        from .run_capsules import capsule_sha256
        capsules = []
        for row in rows:
            raw = dict(row)
            snapshot = json.loads(raw["snapshot_json"])
            capsules.append({
                "id": raw["id"],
                "task_id": raw["task_id"],
                "parent_capsule_id": raw["parent_capsule_id"],
                "created_at": raw["created_at"],
                "template_name": raw["template_name"],
                "capsule_sha256": raw["capsule_sha256"],
                "integrity_verified": (
                    capsule_sha256(
                        task_id=raw["task_id"],
                        parent_capsule_id=raw["parent_capsule_id"],
                        created_at=raw["created_at"],
                        template_name=raw["template_name"],
                        snapshot=snapshot,
                    ) == raw["capsule_sha256"]
                ),
                # The recorded result's status as summarised at settlement,
                # else the live task's status. With neither, the task row
                # was removed before any result was written: that is its
                # own state, never "pending" (nothing is left that could
                # run or settle).
                "status": (raw["result_status"]
                           or raw["task_status"] or "removed"),
                "result_recorded_at": raw["recorded_at"],
                "task_present": bool(raw["task_present"]),
                "created_by": snapshot.get("created_by"),
                "environment": snapshot.get("environment") or {},
                "image_ref": (snapshot.get("template") or {}).get("image_ref"),
                # None = not known at settlement, or no result yet (the
                # status says which).
                "runtime_seconds": raw["runtime_seconds"],
                "actual_cost_cents": raw["actual_cost_cents"],
                # Phase 118: present only on a cluster group member.
                **({"group": snapshot["group"]}
                   if snapshot.get("group") else {}),
            })
        return capsules

    def finalize_run_capsule(self, task_id: str) -> bool:
        """Insert terminal evidence once. Returns False for legacy/already-settled."""
        row = self._execute(
            """SELECT t.*, c.id AS immutable_capsule_id, c.snapshot_json
                 FROM tasks t JOIN run_capsules c ON c.task_id = t.id
                WHERE t.id = ?""",
            (task_id,),
        ).fetchone()
        if not row or row["status"] not in self.FINISHED_STATUSES:
            return False
        existing = self._execute(
            "SELECT capsule_id FROM run_capsule_results WHERE capsule_id = ?",
            (row["immutable_capsule_id"],),
        ).fetchone()
        if existing:
            return False

        from .run_capsules import (
            canonical_json,
            image_digest_from_logs,
            sha256_text,
        )
        task = self._task_row(row)
        snapshot = json.loads(row["snapshot_json"])
        logs = self.get_task_logs(task_id)
        cost = self.task_costs().get(task_id, {})
        launch = (self.find_launch_by_instance(task.get("instance_id"))
                  if task.get("instance_id") else None)
        output_paths = task.get("output_paths") or []
        output_artifacts = [
            {"path": path, "sha256": None, "checksum_status": "not_captured"}
            for path in output_paths
        ]
        result = {
            "status": task["status"],
            "started_at": task.get("started_at"),
            "finished_at": task.get("finished_at"),
            "instance_id": task.get("instance_id"),
            "launch_id": task.get("launch_id"),
            "exit_code": task.get("exit_code"),
            "error": task.get("error"),
            "output_paths": output_paths,
            "output_artifacts": output_artifacts,
            # Integrity of the declared output manifest is always known.
            # Content hashes stay explicitly unknown unless a workload
            # supplies them; recursively hashing multi-terabyte checkpoints
            # after completion would burn paid GPU time unexpectedly.
            "output_manifest_sha256": sha256_text(
                canonical_json(output_artifacts)),
            "logs": logs,
            "logs_sha256": sha256_text(canonical_json(logs)),
            "log_line_count": len(logs),
            "runtime_seconds": cost.get("runtime_seconds"),
            "actual_cost_cents": cost.get("actual_cost_cents"),
            "resolved_image_digest": image_digest_from_logs(
                logs, snapshot["template"]["image_ref"]),
            "actual_environment": {
                "provider": (launch or {}).get("provider"),
                "gpu_type": (launch or {}).get("launched_type"),
                "region": (launch or {}).get("region"),
                "filesystem": self.filesystem_of(task.get("instance_id") or "")
                    or task.get("filesystem"),
            },
        }
        payload = canonical_json(result)
        capsule_id = row["immutable_capsule_id"]
        recorded_at = utcnow()
        # The record and its list summary go in together or not at all: a
        # result with no summary would read in the list as a run that
        # never settled.
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                inserted = self._conn.execute(
                    """INSERT OR IGNORE INTO run_capsule_results
                       (capsule_id, recorded_at, status, result_json,
                        result_sha256)
                       VALUES (?, ?, ?, ?, ?)""",
                    (capsule_id, recorded_at, task["status"], payload,
                     sha256_text(payload)),
                ).rowcount == 1
                if inserted:
                    self._conn.execute(
                        self._INSERT_RESULT_SUMMARY,
                        (capsule_id, recorded_at,
                         *self._result_summary(result)))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return inserted

    def next_queued_task(self) -> dict | None:
        row = self._execute(
            "SELECT * FROM tasks WHERE status = 'queued' ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        return self._task_row(row) if row else None

    def queued_tasks(self) -> list[dict]:
        """All queued tasks, oldest first. The dispatcher scans these to find
        the first one with an eligible instance (auto-managed jobs bind to
        their own launched instance; manual jobs take any free one)."""
        rows = self._execute(
            "SELECT * FROM tasks WHERE status = 'queued' ORDER BY created_at, id"
        ).fetchall()
        return [self._task_row(r) for r in rows]

    # -- auto-manage lifecycle queries -----------------------------------------

    def pending_auto_managed_tasks(self) -> list[dict]:
        """ALL auto-managed jobs without a machine, oldest first. The lifecycle
        loop scans these for the first one that can have one, so a job that
        waits for a parent, for a GPU or for its cloud does not keep a younger
        one from the launch slot, which it does not hold itself."""
        rows = self._execute(
            """SELECT * FROM tasks
                WHERE auto_manage = 1 AND lifecycle IN ('queued', 'waiting')
                ORDER BY created_at, id"""
        ).fetchall()
        return [self._task_row(r) for r in rows]

    def active_auto_managed_task(self) -> dict | None:
        """The auto-managed job currently holding the instance slot, if any.

        v1 is sequential (one in flight at a time); if more than one ever
        exists, the oldest is returned so it drains first."""
        placeholders = ", ".join("?" for _ in self._OWNING_LIFECYCLE)
        row = self._execute(
            f"""SELECT * FROM tasks
                 WHERE auto_manage = 1 AND lifecycle IN ({placeholders})
                 ORDER BY created_at, id LIMIT 1""",
            self._OWNING_LIFECYCLE,
        ).fetchone()
        return self._task_row(row) if row else None

    def found_for_cancelled_jobs(self, detail: str) -> list[tuple[str, str]]:
        """(job, instance) for each machine that was found only after its
        create got no answer, and whose job had been cancelled by then.
        `detail` is what a job says that nobody has settled this for yet. A
        machine that another job was given to is somebody's by now."""
        rows = self._execute(
            """SELECT tasks.id, launches.lambda_instance_id FROM launches
                 JOIN tasks ON tasks.launch_id = launches.id
                WHERE tasks.auto_manage = 1 AND tasks.lifecycle = 'cancelled'
                  AND tasks.lifecycle_detail = ?
                  AND launches.status IN ('booting', 'active')
                  AND launches.create_unconfirmed_at IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM tasks AS other
                       WHERE launches.lambda_instance_id IN (
                             other.instance_id, other.target_instance_id))""",
            (detail,)).fetchall()
        return [(row[0], row[1]) for row in rows]

    def owns_a_machine(self, task: dict) -> bool:
        """Is this an auto-managed job whose machine is not ended yet?"""
        return bool(task["auto_manage"]) and task["lifecycle"] in self._OWNING_LIFECYCLE

    def unfinished_instance_ids(self) -> set[str]:
        """Running instances whose setup is known not to have finished
        (Orchestrator._look_at_setup_again takes that back)."""
        rows = self._execute(
            "SELECT lambda_instance_id AS iid FROM launches WHERE status = 'active' "
            "AND error IS NOT NULL AND error != '' AND lambda_instance_id IS NOT NULL")
        return {row["iid"] for row in rows.fetchall()}

    def auto_managed_instance_ids(self) -> set[str]:
        """Instance ids owned by an in-flight auto-managed job. The idle loop
        skips these (their lifecycle owns teardown) and manual jobs never
        dispatch onto them."""
        placeholders = ", ".join("?" for _ in self._OWNING_LIFECYCLE)
        rows = self._execute(
            f"""SELECT DISTINCT l.lambda_instance_id AS iid
                  FROM tasks t JOIN launches l ON t.launch_id = l.id
                 WHERE t.auto_manage = 1
                   AND t.lifecycle IN ({placeholders})
                   AND l.lambda_instance_id IS NOT NULL""",
            self._OWNING_LIFECYCLE,
        ).fetchall()
        return {r["iid"] for r in rows}

    def running_tasks(self) -> list[dict]:
        """All currently-running tasks. The dispatcher derives per-instance
        busy state from these (which box is running what)."""
        rows = self._execute(
            "SELECT * FROM tasks WHERE status = 'running'"
        ).fetchall()
        return [self._task_row(r) for r in rows]

    def running_task_count(self) -> int:
        row = self._execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE status = 'running'"
        ).fetchone()
        return row["n"]

    def queued_dependents(self, task_id: str) -> list[dict]:
        """Queued tasks whose depends_on names task_id. These still need the
        parent row to gate on (the dependency check reads parent rows live),
        so deleting the parent out from under them would leave a dangling
        edge. A Python scan, not JSON SQL: the queued list is small."""
        return [t for t in self.queued_tasks()
                if task_id in (t.get("depends_on") or [])]

    REMOVED_BEFORE_RUN = "removed from the queue before it ran"

    def delete_task(self, task_id: str) -> None:
        """Remove one task and its logs (used by the Job History 'remove').

        A QUEUED task is settled first, as 'skipped' with the reason: it
        never ran and now never will. Its run capsule gets that result in
        the same step, because once the row is gone nothing can write one
        and the capsule would read as still waiting forever. A finished
        task's capsule is already settled, and a legacy row has none; both
        make finalize_run_capsule a no-op.
        """
        task = self.get_task(task_id)
        if task is not None and task["status"] == "queued":
            self.update_task(task_id, status="skipped", finished_at=utcnow(),
                             error=self.REMOVED_BEFORE_RUN)
        self.finalize_run_capsule(task_id)
        with self._lock:
            self._conn.execute("DELETE FROM task_logs WHERE task_id = ?",
                               (task_id,))
            self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            self._conn.commit()

    # Terminal statuses history-clearing may remove. 'skipped' (a dependent
    # that never ran because its parent did not succeed) is finished too.
    FINISHED_STATUSES = ("succeeded", "failed", "skipped")

    def delete_finished_tasks(self) -> int:
        """Clear finished (succeeded/failed/skipped) tasks and their logs.
        Active jobs (queued/running) are left untouched, and so is any
        finished task a QUEUED task still depends on - clearing a succeeded
        parent while its child waits to dispatch would sever the edge the
        child's gate reads. An auto-managed one stays until its machine is
        ended, which follows the job's row: without it nobody did (Phase 249).
        Returns the count removed."""
        keep = {dep for t in self.queued_tasks()
                for dep in (t.get("depends_on") or [])}
        owning = ", ".join("?" for _ in self._OWNING_LIFECYCLE)
        keep |= {r["id"] for r in self._execute(
            f"SELECT id FROM tasks WHERE auto_manage = 1 "
            f"AND lifecycle IN ({owning})", self._OWNING_LIFECYCLE)}
        keep |= {t["id"] for t in self.tasks_with_results_to_copy()}
        placeholders = ", ".join("?" for _ in self.FINISHED_STATUSES)
        with self._lock:
            ids = [r["id"] for r in self._conn.execute(
                f"SELECT id FROM tasks WHERE status IN ({placeholders})",
                self.FINISHED_STATUSES,
            ).fetchall() if r["id"] not in keep]
            for tid in ids:
                self._conn.execute("DELETE FROM task_logs WHERE task_id = ?",
                                   (tid,))
                self._conn.execute("DELETE FROM tasks WHERE id = ?", (tid,))
            self._conn.commit()
            return len(ids)

    # -- task logs ---------------------------------------------------------------

    def append_task_log(self, task_id: str, line: str,
                        box_line: int | None = None,
                        at: str | None = None) -> None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 AS seq FROM task_logs WHERE task_id = ?",
                (task_id,),
            )
            seq = cur.fetchone()["seq"]
            self._conn.execute(
                "INSERT INTO task_logs (task_id, seq, at, line, box_line) "
                "VALUES (?, ?, ?, ?, ?)",
                (task_id, seq, at or utcnow(), line, box_line),
            )
            self._conn.commit()

    def last_box_line(self, task_id: str) -> int | None:
        """How many lines of the box's own log are here; 0 when none came
        yet, None for a job started before they were counted."""
        row = self._execute(
            "SELECT box_line FROM task_logs WHERE task_id = ? "
            "AND box_line IS NOT NULL ORDER BY seq DESC LIMIT 1",
            (task_id,)).fetchone()
        return row["box_line"] if row else None

    def get_task_logs(self, task_id: str, tail: int | None = None,
                      after: int = -1) -> list[dict]:
        """The lines after number `after` (the first line is number 0), the
        newest `tail` of them."""
        if tail is None:
            return self.get_task_logs_after(task_id, after)
        rows = self._execute(
            """SELECT * FROM (
                   SELECT task_id, seq, at, line FROM task_logs
                   WHERE task_id = ? AND seq > ?
                   ORDER BY seq DESC LIMIT ?
               ) ORDER BY seq""",
            (task_id, after, tail),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_task_logs_after(self, task_id: str, after_seq: int = -1) -> list[dict]:
        rows = self._execute(
            "SELECT task_id, seq, at, line FROM task_logs "
            "WHERE task_id = ? AND seq > ? ORDER BY seq",
            (task_id, after_seq),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- task events (Phase 71) --------------------------------------------------

    def record_task_event(self, task_id: str, kind: str, detail: dict | str | None = None,
                          instance_id: str | None = None, cost_cents_at_event: int = 0) -> None:
        if detail is not None and not isinstance(detail, str):
            detail = json.dumps(detail)
        self._execute(
            """INSERT INTO task_events (task_id, at, kind, detail, instance_id, cost_cents_at_event)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (task_id, utcnow(), kind, detail, instance_id, cost_cents_at_event),
        )

    def get_task_events(self, task_id: str) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id",
            (task_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_task_events_after(self, task_id: str, after_id: int = 0) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM task_events WHERE task_id = ? AND id > ? ORDER BY id",
            (task_id, after_id),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- autopilot runs ---------------------------------------------------------------

    def create_agent_run(self, *, goal: str, brain_instance_id: str,
                         brain_model: str, max_steps: int,
                         gated_actions: tuple[str, ...] = (),
                         created_by: str | None = None,
                         token_budget: int | None = None) -> str:
        run_id = uuid.uuid4().hex[:12]
        self._execute(
            """INSERT INTO agent_runs
               (id, created_at, goal, brain_instance_id, brain_model,
                status, max_steps, require_approval, approval_policy,
                created_by, token_budget, tokens_used, tokens_estimated)
               VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, 0, 0)""",
            (run_id, utcnow(), goal, brain_instance_id, brain_model,
             max_steps, 1 if gated_actions else 0,
             json.dumps(sorted(gated_actions)), created_by, token_budget),
        )
        return run_id

    def add_agent_run_tokens(self, run_id: str, tokens: int, *, estimated: bool) -> None:
        self._execute(
            """UPDATE agent_runs SET tokens_used = COALESCE(tokens_used, 0) + ?,
               tokens_estimated = MAX(COALESCE(tokens_estimated, 0), ?) WHERE id = ?""",
            (tokens, int(estimated), run_id))

    # -- approvals (Phase 36) -----------------------------------------------------

    def create_approval(self, run_id: str, seq: int, action: str,
                        args: dict) -> str:
        approval_id = uuid.uuid4().hex[:12]
        self._execute(
            """INSERT INTO approvals (id, run_id, seq, action, args,
               status, created_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
            (approval_id, run_id, seq, action, json.dumps(args), utcnow()),
        )
        return approval_id

    def get_approval(self, approval_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM approvals WHERE id = ?", (approval_id,)
        ).fetchone()
        if row is None:
            return None
        approval = dict(row)
        approval["args"] = json.loads(approval["args"])
        return approval

    def decide_approval(self, approval_id: str, status: str) -> bool:
        """pending -> approved/denied/expired. False if already decided
        (the WHERE guard makes concurrent decisions race-safe)."""
        cur = self._execute(
            """UPDATE approvals SET status = ?, decided_at = ?
               WHERE id = ? AND status = 'pending'""",
            (status, utcnow(), approval_id),
        )
        return cur.rowcount > 0

    def expire_approvals(self, run_id: str) -> int:
        """Expire the pending cards of a run that can no longer act on a
        decision. Returns how many."""
        return self._execute(
            """UPDATE approvals SET status = 'expired', decided_at = ?
                WHERE run_id = ? AND status = 'pending'""", (utcnow(), run_id)).rowcount

    def approval_of_step(self, run_id: str, seq: int) -> str | None:
        """What became of the question about this step. None: nobody was asked."""
        row = self._execute(
            """SELECT status FROM approvals WHERE run_id = ? AND seq = ?
               ORDER BY created_at DESC LIMIT 1""", (run_id, seq)).fetchone()
        return row and row["status"]

    def pending_approvals(self) -> list[dict]:
        # run_goal is the Autopilot run's goal, or (Phase 119) the agent
        # harness session's title for a card whose run_id is
        # "harness:<session id>". The second join is additive: an Autopilot
        # run id is 12 hex characters and can never equal "harness:...",
        # so Autopilot rows come back exactly as before. Its first
        # condition (h.id = substr(...)) only lets SQLite use the session
        # primary key; the second is the real match.
        rows = self._execute(
            """SELECT a.*, COALESCE(r.goal, h.title) AS run_goal
               FROM approvals a
               LEFT JOIN agent_runs r ON a.run_id = r.id
               LEFT JOIN harness_sessions h
                      ON h.id = substr(a.run_id, 9)
                     AND a.run_id = 'harness:' || h.id
               WHERE a.status = 'pending' ORDER BY a.created_at""",
        ).fetchall()
        out = []
        for r in rows:
            approval = dict(r)
            approval["args"] = json.loads(approval["args"])
            out.append(approval)
        return out

    def update_agent_run(self, run_id: str, **fields: Any) -> None:
        allowed = {"status", "steps_taken", "summary", "error", "finished_at",
                   "resumed_at", "doing", "max_steps", "token_budget",
                   "brain_instance_id", "brain_model"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown agent_run fields: {unknown}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(
            f"UPDATE agent_runs SET {cols} WHERE id = ?",
            (*fields.values(), run_id),
        )

    @staticmethod
    def _run_row(row: sqlite3.Row) -> dict:
        run = dict(row)
        raw = run.get("approval_policy")
        run["approval_policy"] = json.loads(raw) if raw else []
        run["require_approval"] = bool(run.get("require_approval"))
        run["tokens_estimated"] = bool(run["tokens_estimated"])
        run["doing"] = json.loads(run["doing"]) if run["doing"] else None
        return run

    def get_agent_run(self, run_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM agent_runs WHERE id = ?", (run_id,)
        ).fetchone()
        return self._run_row(row) if row else None

    def list_agent_runs(self, limit: int = 50) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC, id LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._run_row(r) for r in rows]

    def count_agent_runs(self) -> int:
        return self._execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]

    def add_agent_step(self, run_id: str, seq: int, *, thought: str,
                       action: str, args: dict, result: dict) -> None:
        self._execute(
            """INSERT INTO agent_steps (run_id, seq, at, thought, action,
               args, result) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, seq, utcnow(), thought, action,
             json.dumps(args), json.dumps(result)),
        )

    def get_agent_steps(self, run_id: str) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM agent_steps WHERE run_id = ? ORDER BY seq",
            (run_id,),
        ).fetchall()
        steps = []
        for r in rows:
            step = dict(r)
            step["args"] = json.loads(step["args"])
            step["result"] = json.loads(step["result"])
            steps.append(step)
        return steps

    def agent_runs_left_running(self, until: str) -> list[str]:
        """The runs that a backend which has ended left 'running'. `until`: when
        this one started, as it may ask later than that and has its own by then."""
        return [r["id"] for r in self._execute(
            """SELECT id FROM agent_runs WHERE status = 'running'
               AND COALESCE(resumed_at, created_at) <= ? ORDER BY created_at""", (until,))]

    # -- notifications (Phase 37) ---------------------------------------------------

    def create_notification(self, *, kind: str, title: str, body: str = "",
                            ref: str | None = None, files: str | None = None) -> str:
        notification_id = uuid.uuid4().hex[:12]
        self._execute(
            """INSERT INTO notifications (id, at, kind, title, body, ref, files, read)
               VALUES (?, ?, ?, ?, ?, ?, ?, 0)""",
            (notification_id, utcnow(), kind, title, body, ref, files),
        )
        return notification_id

    def list_notifications(self, *, unread_only: bool = False,
                           limit: int = 50) -> list[dict]:
        where = "AND read = 0 " if unread_only else ""
        rows = self._execute(
            f"""SELECT id, at, kind, title, body, ref, files, read FROM notifications
                WHERE cleared = 0 {where}ORDER BY at DESC, rowid DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        about = self._what_is_there({r["ref"] for r in rows if r["ref"]})
        said = []
        for r in rows:
            row = dict(r)
            # Files that were saved outlive their machine, and are what it is about.
            files = row.pop("files")
            said.append({**row, "read": bool(r["read"]),
                         "about": {"files": files} if files else about.get(r["ref"])})
        return said

    def _what_is_there(self, refs: set[str]) -> dict[str, dict]:
        """What each of these notifications is about, as long as it can be opened:
        {"job": id}, {"machine": id}, {"run": id}, {"session": id}, {"comparison": id}
        or {"watch": id}.
        Nothing for a job that was removed and a machine that has ended (Phase 642).
        A watch stands for the machine it launched, as long as that runs (645)."""
        # "idle:<machine>", "<job>:cloud": who wants to ring once adds a word.
        parts = {ref: [ref, *ref.split(":")] for ref in refs}
        asked = json.dumps([part for some in parts.values() for part in some])
        live = ",".join(f"'{status}'" for status in LIVE_LAUNCH_STATUSES)
        machine = f"""lambda_instance_id FROM launches
                      WHERE lambda_instance_id IS NOT NULL AND status IN ({live}) AND"""
        found: dict[str, dict] = {}
        for what, select in (
            ("job", "id, id FROM tasks WHERE id"),
            ("run", "id, id FROM agent_runs WHERE id"),
            ("session", "id, id FROM harness_sessions WHERE id"),
            ("comparison", "id, id FROM harness_evals WHERE id"),
            ("machine", f"lambda_instance_id, {machine} lambda_instance_id"),
            ("machine", f"id, {machine} id"),
            ("watch", "id, id FROM watches WHERE status != 'cancelled' AND id"),
            ("machine", f"""w.id, l.lambda_instance_id
                            FROM watches w JOIN launches l ON l.id = w.launch_id
                            WHERE l.lambda_instance_id IS NOT NULL
                            AND l.status IN ({live}) AND w.id"""),
        ):
            for named, it in self._execute(
                    f"SELECT {select} IN (SELECT value FROM json_each(?))", (asked,)):
                found[named] = {what: it}
        return {ref: next((found[p] for p in some if p in found), None)
                for ref, some in parts.items()}

    def count_notifications(self, *, unread_only: bool = False) -> int:
        return self._execute(
            "SELECT COUNT(*) FROM notifications WHERE cleared = 0"
            + (" AND read = 0" if unread_only else "")).fetchone()[0]

    def notification_exists(self, kind: str, ref: str) -> bool:
        """Has this exact (kind, ref) already been recorded?

        The dedupe key for notifications that describe an ongoing CONDITION
        rather than an event - "this instance is idle" is true on every
        telemetry tick, and a ping per tick is how a bell becomes noise a
        user learns to ignore. Stored in the table rather than in memory so
        a backend restart does not re-ping what you already dismissed; what
        was cleared from the bell counts as well.
        """
        row = self._execute(
            "SELECT 1 FROM notifications WHERE kind = ? AND ref = ? LIMIT 1",
            (kind, ref),
        ).fetchone()
        return row is not None

    def unread_notification_count(self) -> int:
        row = self._execute(
            "SELECT COUNT(*) AS n FROM notifications WHERE read = 0"
        ).fetchone()
        return row["n"]

    def mark_notifications_read(self, ids: list[str] | None = None) -> int:
        """Mark the given notifications read; ids=None marks everything."""
        if ids is None:
            cur = self._execute("UPDATE notifications SET read = 1 WHERE read = 0")
            return cur.rowcount
        if not ids:
            return 0
        placeholders = ", ".join("?" for _ in ids)
        cur = self._execute(
            f"UPDATE notifications SET read = 1 WHERE id IN ({placeholders})",
            tuple(ids),
        )
        return cur.rowcount

    def clear_notifications(self) -> int:
        """Empty the bell; returns how many were in it. What has a ref leaves
        its row for two months, without a word of what it said: deleted, an
        idle machine rang again a minute after its warning was cleared."""
        two_months_ago = datetime.now(timezone.utc) - timedelta(days=60)
        self._execute("DELETE FROM notifications WHERE cleared = 1 AND at < ?",
                      (two_months_ago.isoformat(),))
        without = self._execute(
            "DELETE FROM notifications WHERE cleared = 0 AND ref IS NULL").rowcount
        return without + self._execute(
            """UPDATE notifications SET cleared = 1, read = 1, title = '', body = '', files = NULL
               WHERE cleared = 0""").rowcount

    # -- /v1 gateway (Phase 116) ----------------------------------------------------

    PROXY_REQUEST_COLUMNS = (
        "request_id", "protocol", "requested_model", "resolved_model",
        "instance_id", "principal", "status_code", "prompt_tokens",
        "cached_tokens", "completion_tokens", "ttft_ms", "total_ms",
        "tokens_per_sec", "tool_calls_count", "tool_repairs_count",
        "stream", "error", "error_code", "created_at",
    )

    def record_proxy_request(self, row: dict, *, keep: int | None = None) -> None:
        """One gateway request. Values that were not measured arrive as
        None and are stored as NULL. `keep` bounds the table: rows older
        than the newest `keep` are dropped."""
        columns = self.PROXY_REQUEST_COLUMNS
        values = [row.get(c) for c in columns]
        values[columns.index("stream")] = 1 if row.get("stream") else 0
        self._execute(
            f"INSERT INTO proxy_requests ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})", tuple(values))
        if keep and keep > 0:
            self._execute(
                "DELETE FROM proxy_requests WHERE id <= "
                "(SELECT MAX(id) FROM proxy_requests) - ?", (keep,))

    @staticmethod
    def _proxy_request_row(row) -> dict:
        out = dict(row)
        out.pop("id", None)
        out["stream"] = bool(out["stream"])
        return out

    def list_proxy_requests(self, *, limit: int = 100,
                            protocol: str | None = None,
                            since: str | None = None) -> list[dict]:
        """Newest first. NULL columns come back as None, untouched."""
        limit = max(1, min(int(limit), 500))
        clauses, params = [], []
        if protocol:
            clauses.append("protocol = ?")
            params.append(protocol)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._execute(
            f"SELECT * FROM proxy_requests {where} ORDER BY id DESC LIMIT ?",
            (*params, limit)).fetchall()
        return [self._proxy_request_row(r) for r in rows]

    def proxy_request_summary(self, *, since: str | None = None,
                              protocol: str | None = None) -> list[dict]:
        """Per (protocol, resolved model): how many requests, how many
        failed, and the token totals and averages over the rows that HAVE
        the measurement. SQL's SUM and AVG skip NULLs and return NULL when
        every row is NULL, which is exactly the rule here: an average over
        nothing is unknown, not zero. `*_measured` says how many rows each
        figure rests on."""
        clauses, params = [], []
        if since:
            # created_at is always written as UTC "+00:00" ISO text, so a
            # `since` normalised the same way compares correctly as text.
            clauses.append("created_at >= ?")
            params.append(since)
        if protocol:
            clauses.append("protocol = ?")
            params.append(protocol)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params = tuple(params)
        rows = self._execute(
            f"""SELECT protocol, resolved_model,
                       COUNT(*) AS requests,
                       SUM(CASE WHEN status_code >= 400 OR error IS NOT NULL
                                THEN 1 ELSE 0 END) AS failed,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(cached_tokens) AS cached_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       COUNT(prompt_tokens) AS usage_measured,
                       COUNT(cached_tokens) AS cache_measured,
                       AVG(ttft_ms) AS avg_ttft_ms,
                       COUNT(ttft_ms) AS ttft_measured,
                       AVG(tokens_per_sec) AS avg_tokens_per_sec,
                       COUNT(tokens_per_sec) AS speed_measured,
                       SUM(tool_calls_count) AS tool_calls,
                       SUM(tool_repairs_count) AS tool_repairs
                  FROM proxy_requests {where}
                 GROUP BY protocol, resolved_model
                 ORDER BY requests DESC, protocol, resolved_model""",
            params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            for key in ("avg_ttft_ms", "avg_tokens_per_sec"):
                if item[key] is not None:
                    item[key] = round(item[key], 2)
            out.append(item)
        return out

    def put_gateway_response(self, response_id: str, *, principal: str,
                             model: str, messages: list[dict],
                             created_at: str, expires_at: str,
                             max_total_bytes: int | None = None) -> None:
        """Keep one /v1/responses conversation. Expired ones are swept on
        every write, and when the store is over max_total_bytes the oldest
        go until it fits: an agent loop that replays its history stores a
        full copy per turn, and this table must not eat the disk."""
        self._execute("DELETE FROM gateway_responses WHERE expires_at <= ?",
                      (created_at,))
        self._put_gateway_response(response_id, principal, model, messages,
                                   created_at, expires_at)
        if max_total_bytes and max_total_bytes > 0:
            # size_bytes is summed, never the conversations themselves: a
            # 200 MB store must not be read through on every write.
            total = self._execute(
                "SELECT COALESCE(SUM(size_bytes), 0) AS n "
                "FROM gateway_responses").fetchone()["n"]
            if total > max_total_bytes:
                oldest = self._execute(
                    """SELECT response_id, size_bytes FROM gateway_responses
                        WHERE response_id != ?
                        ORDER BY created_at ASC, response_id ASC LIMIT 512""",
                    (response_id,)).fetchall()
                doomed = []
                for row in oldest:       # only as many as it takes
                    if total <= max_total_bytes:
                        break
                    doomed.append(row["response_id"])
                    total -= row["size_bytes"]
                for start in range(0, len(doomed), 100):
                    batch = doomed[start:start + 100]
                    self._execute(
                        "DELETE FROM gateway_responses WHERE response_id IN "
                        f"({', '.join('?' for _ in batch)})", tuple(batch))

    def _put_gateway_response(self, response_id: str, principal: str,
                              model: str, messages: list[dict],
                              created_at: str, expires_at: str) -> None:
        # ASCII-escaped JSON: any text survives it (a lone surrogate
        # cannot be written to SQLite as UTF-8), and its length in
        # characters is its size in bytes.
        text = json.dumps(messages)
        self._execute(
            """INSERT INTO gateway_responses
                   (response_id, principal, model, messages, size_bytes,
                    created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(response_id) DO UPDATE SET
                   principal = excluded.principal, model = excluded.model,
                   messages = excluded.messages,
                   size_bytes = excluded.size_bytes,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (response_id, principal, model, text, len(text),
             created_at, expires_at))

    def get_gateway_response(self, response_id: str, *,
                             now: str) -> dict | None:
        """A stored conversation that has not expired, else None."""
        row = self._execute(
            "SELECT * FROM gateway_responses WHERE response_id = ? "
            "AND expires_at > ?", (response_id, now)).fetchone()
        if row is None:
            return None
        try:
            messages = json.loads(row["messages"])
        except json.JSONDecodeError:
            return None
        if not isinstance(messages, list):
            return None
        return {"response_id": row["response_id"],
                "principal": row["principal"], "model": row["model"],
                "messages": messages, "created_at": row["created_at"],
                "expires_at": row["expires_at"]}

    # -- autowake aliases (Phase 117) -------------------------------------------------

    AUTOWAKE_CONFIG_COLUMNS = (
        "name", "model_id", "provider", "instance_type", "region",
        "filesystem", "max_active_seconds", "idle_timeout_seconds",
        "max_lifetime_seconds", "require_approval", "options", "created_by",
    )
    AUTOWAKE_STATE_COLUMNS = (
        "state", "wake_id", "wake_started_at", "woken_by", "approval_id",
        "launch_id", "task_id", "instance_id", "awake_at", "last_refusal",
        "last_refusal_code", "last_refusal_at", "last_slept_at",
        "failed_wakes",
    )

    @staticmethod
    def _autowake_row(row) -> dict:
        out = dict(row)
        out["require_approval"] = bool(out["require_approval"])
        try:
            options = json.loads(out["options"] or "{}")
        except json.JSONDecodeError:
            options = {}
        out["options"] = options if isinstance(options, dict) else {}
        return out

    def get_autowake_alias(self, name: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM autowake_aliases WHERE name = ?", (name,)
        ).fetchone()
        return self._autowake_row(row) if row else None

    def list_autowake_aliases(self) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM autowake_aliases ORDER BY name").fetchall()
        return [self._autowake_row(r) for r in rows]

    def save_autowake_alias(self, alias: dict) -> bool:
        """Create the alias, or replace its configuration. False when the
        alias exists and is NOT at rest (waking, awake, or still pointing
        at a launch): the configuration a running wake was admitted under
        is never rewritten underneath it. A saved alias starts with a
        clean slate (no remembered refusal, no failed wakes): saving it
        again is how a person lets it wake after it gave up."""
        now = utcnow()
        values = dict(alias)
        values["require_approval"] = 1 if alias.get("require_approval") else 0
        values["options"] = json.dumps(alias.get("options") or {})
        columns = self.AUTOWAKE_CONFIG_COLUMNS
        cur = self._execute(
            f"""INSERT INTO autowake_aliases
                    ({', '.join(columns)}, created_at, updated_at)
                VALUES ({', '.join('?' for _ in columns)}, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    {', '.join(f'{c} = excluded.{c}'
                               for c in columns if c != 'name')},
                    updated_at = excluded.updated_at,
                    last_refusal = NULL, last_refusal_code = NULL,
                    last_refusal_at = NULL, failed_wakes = 0
                WHERE autowake_aliases.state = 'sleeping'
                  AND autowake_aliases.launch_id IS NULL""",
            (*(values.get(c) for c in columns), now, now))
        return cur.rowcount > 0

    def delete_autowake_alias(self, name: str) -> bool:
        cur = self._execute(
            "DELETE FROM autowake_aliases WHERE name = ?", (name,))
        return cur.rowcount > 0

    def claim_autowake_wake(self, name: str, wake_id: str,
                            woken_by: str) -> bool:
        """sleeping -> waking, for exactly one caller. THE single-flight
        point: the WHERE clause lets one UPDATE through however many
        requests (or processes) try at once, so whoever gets True is the
        only one that may go on to launch. An alias still pointing at a
        launch is not claimable: its last machine has not gone yet."""
        cur = self._execute(
            """UPDATE autowake_aliases
                  SET state = 'waking', wake_id = ?, wake_started_at = ?,
                      woken_by = ?, approval_id = NULL, launch_id = NULL,
                      task_id = NULL, instance_id = NULL, awake_at = NULL
                WHERE name = ? AND state = 'sleeping'
                  AND launch_id IS NULL""",
            (wake_id, utcnow(), woken_by, name))
        return cur.rowcount > 0

    def take_autowake_approval(self, name: str, approval_id: str) -> bool:
        """Clear a waking alias's approval, for exactly one caller: the one
        that gets True acts on the decision (launches, or puts the alias
        back to sleep). Same compare-and-set idea as the claim."""
        cur = self._execute(
            """UPDATE autowake_aliases SET approval_id = NULL
                WHERE name = ? AND state = 'waking' AND approval_id = ?""",
            (name, approval_id))
        return cur.rowcount > 0

    def update_autowake_alias(self, name: str, wake_id: str | None,
                              **fields: Any) -> bool:
        """Set state columns on the alias, but only while it is still on
        the wake the caller read (`wake_id`; None = never woken). False
        when the row has moved on or is gone - the caller's picture was
        stale, and its update is dropped rather than applied to a
        different wake."""
        unknown = set(fields) - set(self.AUTOWAKE_STATE_COLUMNS)
        if unknown:
            raise ValueError(f"not autowake state column(s): {unknown}")
        if not fields:
            return False
        cur = self._execute(
            f"""UPDATE autowake_aliases
                   SET {', '.join(f'{c} = ?' for c in fields)}
                 WHERE name = ? AND wake_id IS ?""",
            (*fields.values(), name, wake_id))
        return cur.rowcount > 0

    def find_launch_by_purpose_tag(self, tag: str) -> dict | None:
        """The newest launch whose purpose contains `tag`. Autowake writes
        its wake id into the purpose, so a wake whose backend stopped
        between "launch admitted" and "launch id written on the alias" can
        still find its machine instead of launching another."""
        escaped = (tag.replace("\\", "\\\\").replace("%", "\\%")
                   .replace("_", "\\_"))
        row = self._execute(
            """SELECT * FROM launches WHERE purpose LIKE ? ESCAPE '\\'
               ORDER BY created_at DESC LIMIT 1""",
            (f"%{escaped}%",)).fetchone()
        return self._launch_dict(row) if row else None

    def task_for_launch(self, launch_id: str) -> dict | None:
        """The (newest) task bound to this launch at enqueue time."""
        row = self._execute(
            """SELECT * FROM tasks WHERE target_launch_id = ?
               ORDER BY created_at DESC, id LIMIT 1""",
            (launch_id,)).fetchone()
        return self._task_row(row) if row else None

    # -- preferences (Phase 37) -----------------------------------------------------

    def get_preferences(self, key: str) -> dict | None:
        row = self._execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        try:
            value = json.loads(row["value"])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def set_preferences(self, key: str, value: dict) -> None:
        self._execute(
            """INSERT INTO preferences (key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (key, json.dumps(value)),
        )

    # -- instance display names (Phase 39) --------------------------------------------

    def set_instance_name(self, instance_id: str, name: str) -> None:
        """Set (or clear, with an empty name) the user's display name."""
        if name:
            self._execute(
                """INSERT INTO instance_names (instance_id, name)
                   VALUES (?, ?)
                   ON CONFLICT(instance_id) DO UPDATE SET name = excluded.name""",
                (instance_id, name),
            )
        else:
            self._execute(
                "DELETE FROM instance_names WHERE instance_id = ?",
                (instance_id,),
            )

    def name_machine(self, instance_id: str, short: str) -> None:
        """Call a machine by its GPU and a number, when nobody named it."""
        launch = self.find_launch_by_instance(instance_id) or {}
        names = self.instance_names()
        if launch.get("name") or instance_id in names:
            return
        given = self._execute("SELECT name FROM launches WHERE name IS NOT NULL").fetchall()
        self.set_instance_name(
            instance_id, next_name(short, [*names.values(), *(r["name"] for r in given)]))

    def machine_types(self) -> dict[tuple[str, str], str]:
        """(cloud, type) to what the cloud calls it, for every type ever read."""
        return {(r["provider"], r["name"]): r["description"]
                for r in self._execute("SELECT * FROM machine_types").fetchall()}

    def note_machine_types(self, provider: str, described: dict[str, str]) -> None:
        """What a catalog that was just read calls its types. Writes only news."""
        known = self.machine_types()
        for name, description in described.items():
            if description and known.get((provider, name)) != description:
                self._execute(
                    """INSERT INTO machine_types (provider, name, description)
                       VALUES (?, ?, ?) ON CONFLICT(provider, name)
                       DO UPDATE SET description = excluded.description""",
                    (provider, name, description))

    def clouds_with(self, machine_type: str) -> list[str]:
        """The clouds whose catalog had this type, of every one ever read."""
        return [r["provider"] for r in self._execute(
            "SELECT provider FROM machine_types WHERE name = ? ORDER BY provider",
            (machine_type,)).fetchall()]

    def gpu_words(self, provider: str | None, name: str) -> str:
        """A machine type for a person: "1x A10 (24 GB PCIe)", not "gpu_1x_a10".
        The type itself when its cloud's catalog was never read."""
        row = self._execute(
            "SELECT description FROM machine_types WHERE provider = ? AND name = ?",
            (provider or "lambda", name)).fetchone()
        return row["description"] if row else name

    def instance_names(self) -> dict[str, str]:
        rows = self._execute("SELECT * FROM instance_names").fetchall()
        return {r["instance_id"]: r["name"] for r in rows}

    def machine_names(self) -> dict[str, str]:
        """What machine_name says of each machine that was ever launched: its
        name, from its card or else its launch, or else its type."""
        launched = self._execute(
            """SELECT lambda_instance_id AS id,
                      COALESCE(name, launched_type, requested_type) AS name
               FROM launches WHERE lambda_instance_id IS NOT NULL ORDER BY rowid""").fetchall()
        return {**{r["id"]: r["name"] for r in launched}, **self.instance_names()}

    def machine_name(self, instance_id: str) -> str:
        """What a person calls this machine: the name they gave it, on its
        card or else at its launch, or its type. The end of its id is added
        to a type only when another such machine runs as well (Phase 487)."""
        named = self._execute("SELECT name FROM instance_names WHERE instance_id = ?",
                              (instance_id,)).fetchone()
        if named:
            return named["name"]
        launch = self.find_launch_by_instance(instance_id) or {}
        if launch.get("name"):
            return launch["name"]
        kind = launch.get("launched_type") or launch.get("requested_type")
        if not kind:
            return f"machine {instance_id[:12]}"
        marks = ",".join("?" for _ in LIVE_LAUNCH_STATUSES)
        alike = self._execute(
            f"""SELECT 1 FROM launches
                 WHERE COALESCE(launched_type, requested_type) = ?
                   AND lambda_instance_id != ? AND status IN ({marks})""",
            (kind, instance_id, *LIVE_LAUNCH_STATUSES)).fetchone()
        return f"{kind} (...{instance_id[-6:]})" if alike else kind

    # -- project brief --------------------------------------------------------------

    def get_project_brief(self) -> dict:
        """The brief and who wrote it. updated_by / updated_by_role are
        None when that is not known: no brief yet, a row from before the
        columns existed, or a text the recorded writer did not store (a
        build that does not record the writer replaced it; see
        writer_content_sha256 in the schema)."""
        row = self._execute(
            "SELECT content, updated_at, updated_by, updated_by_role, "
            "writer_content_sha256 FROM project_brief WHERE id = 1"
        ).fetchone()
        if row is None:
            return {"content": "", "updated_at": None,
                    "updated_by": None, "updated_by_role": None}
        writer_known = row["writer_content_sha256"] == _brief_sha256(row["content"])
        return {"content": row["content"], "updated_at": row["updated_at"],
                "updated_by": row["updated_by"] if writer_known else None,
                "updated_by_role": row["updated_by_role"] if writer_known else None}

    def set_project_brief(self, content: str, *, updated_by: str | None = None,
                          updated_by_role: str | None = None) -> None:
        """Replace the brief. The writer's name and role are replaced with
        it, never kept from the previous brief: a caller that names no
        writer stores "not recorded"."""
        self._execute(
            """INSERT INTO project_brief
                   (id, content, updated_at, updated_by, updated_by_role,
                    writer_content_sha256)
               VALUES (1, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   content = excluded.content,
                   updated_at = excluded.updated_at,
                   updated_by = excluded.updated_by,
                   updated_by_role = excluded.updated_by_role,
                   writer_content_sha256 = excluded.writer_content_sha256""",
            (content, utcnow(), updated_by, updated_by_role, _brief_sha256(content)),
        )

    # -- capacity watches -----------------------------------------------------------

    @staticmethod
    def _watch_row(row: sqlite3.Row) -> dict:
        watch = dict(row)
        watch["region"] = watch["region"] or None       # any region
        watch["free_in"] = json.loads(watch["free_in"]) if watch["free_in"] else None
        return watch

    def create_watch(self, *, instance_type: str, region: str | None,
                     filesystem: str | None, auto_launch: bool,
                     created_by: str | None = None,
                     provider: str = "lambda") -> str:
        watch_id = uuid.uuid4().hex[:12]
        self._execute(
            """INSERT INTO watches
               (id, created_at, instance_type, region, filesystem,
                auto_launch, status, created_by, provider)
               VALUES (?, ?, ?, ?, ?, ?, 'watching', ?, ?)""",
            (watch_id, utcnow(), instance_type, region or "", filesystem,
             int(auto_launch), created_by, provider),
        )
        return watch_id

    def update_watch(self, watch_id: str, **fields: Any) -> None:
        allowed = {"status", "last_checked", "triggered_at", "launch_id", "detail",
                   "free_in"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown watch fields: {unknown}")
        if "free_in" in fields:
            fields["free_in"] = json.dumps(fields["free_in"])
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(
            f"UPDATE watches SET {cols} WHERE id = ?", (*fields.values(), watch_id)
        )

    def get_watch(self, watch_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM watches WHERE id = ?", (watch_id,)
        ).fetchone()
        return self._watch_row(row) if row else None

    # -- terminations under way (Phase 581) -----------------------------------------

    def begin_ending(self, instance_id: str, *, asked_by: str | None, **choices) -> str:
        ending_id = uuid.uuid4().hex[:12]
        self._execute(
            "INSERT INTO endings (id, instance_id, asked_at, asked_by, choices) "
            "VALUES (?, ?, ?, ?, ?)",
            (ending_id, instance_id, utcnow(), asked_by, json.dumps(choices)))
        return ending_id

    def endings(self) -> list[dict]:
        """The oldest first."""
        rows = self._execute("SELECT * FROM endings ORDER BY asked_at, rowid").fetchall()
        return [{**dict(r), "choices": json.loads(r["choices"])} for r in rows]

    def ending_sent(self, instance_id: str) -> None:
        self._execute("UPDATE endings SET sent_at = ? WHERE instance_id = ?",
                      (utcnow(), instance_id))

    def ending_unheard(self, instance_id: str) -> None:
        """Its cloud was told and did not answer: whoever asked knows that,
        and asks again. Only "was that us?" stays open."""
        self._execute("UPDATE endings SET asked_by = NULL WHERE instance_id = ?",
                      (instance_id,))

    def forget_ending(self, ending_id: str) -> None:
        self._execute("DELETE FROM endings WHERE id = ?", (ending_id,))

    def forget_endings(self, instance_id: str) -> None:
        self._execute("DELETE FROM endings WHERE instance_id = ?", (instance_id,))

    def list_watches(self) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM watches ORDER BY created_at DESC"
        ).fetchall()
        return [self._watch_row(r) for r in rows]

    def active_watches(self, status: str = "watching") -> list[dict]:
        rows = self._execute(
            "SELECT * FROM watches WHERE status = ?", (status,)
        ).fetchall()
        return [self._watch_row(r) for r in rows]

    # -- clusters ------------------------------------------------------------------

    def create_cluster(self, *, cluster_id: str, name: str, gpu_type: str,
                       region: str, filesystem: str, node_count: int,
                       head_instance_id: str | None = None,
                       head_ip: str | None = None) -> None:
        self._execute(
            """INSERT INTO clusters (id, name, created_at, status, gpu_type, region,
               filesystem, node_count, head_instance_id, head_ip)
               VALUES (?, ?, ?, 'provisioning', ?, ?, ?, ?, ?, ?)""",
            (cluster_id, name, utcnow(), gpu_type, region, filesystem, node_count,
             head_instance_id, head_ip),
        )

    def create_cluster_with_nodes(self, *, cluster: dict,
                                  nodes: list[dict]) -> None:
        """Write a whole cluster in ONE transaction (Phase 118): the
        cluster row, every node's launch row and every cluster_nodes row,
        or none of them.

        `cluster` carries id, name, gpu_type, region, filesystem,
        node_count, head_instance_id, provider, created_by,
        connection_mode, mesh_mode and mesh_state. Each entry of `nodes`
        carries `launch` (the keyword arguments of _launch_insert,
        launch_id included) and the node's role, node_index and hostname.

        Atomic because the orchestrator admitted the whole cluster with one
        guard, and the pending launch rows written here are what the NEXT
        guard counts. A failure half way (a constraint, a full disk) must
        not leave three admitted nodes of a four-node cluster behind,
        holding guard slots for a cluster nobody can use. The caller does
        not await anything between its guard and this call, so no other
        admission can read the pending count in between.
        """
        now = utcnow()
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """INSERT INTO clusters
                       (id, name, created_at, status, gpu_type, region,
                        filesystem, node_count, head_instance_id, provider,
                        created_by, connection_mode, mesh_mode, mesh_state,
                        mesh_port)
                       VALUES (?, ?, ?, 'provisioning', ?, ?, ?, ?, ?, ?, ?,
                               ?, ?, ?, ?)""",
                    (cluster["id"], cluster["name"], now,
                     cluster["gpu_type"], cluster["region"],
                     cluster["filesystem"], cluster["node_count"],
                     cluster.get("head_instance_id"), cluster.get("provider"),
                     cluster.get("created_by"),
                     cluster.get("connection_mode"),
                     cluster.get("mesh_mode"), cluster.get("mesh_state"),
                     cluster.get("mesh_port")),
                )
                for node in nodes:
                    launch = dict(node["launch"])
                    launch.setdefault("created_at", now)
                    self._conn.execute(*self._launch_insert(**launch))
                    self._conn.execute(
                        """INSERT INTO cluster_nodes
                           (cluster_id, instance_id, role, node_index, status,
                            created_at, hostname, mesh_state)
                           VALUES (?, ?, ?, ?, 'booting', ?, ?, ?)""",
                        (cluster["id"], launch["launch_id"], node["role"],
                         node["node_index"], now, node.get("hostname"),
                         node.get("mesh_state")),
                    )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def add_cluster_node(self, *, cluster_id: str, instance_id: str, role: str,
                         node_index: int, ip: str | None = None,
                         status: str = "provisioning") -> None:
        self._execute(
            """INSERT INTO cluster_nodes (cluster_id, instance_id, role, node_index, ip, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (cluster_id, instance_id, role, node_index, ip, status, utcnow()),
        )

    def update_cluster_status(self, cluster_id: str, status: str,
                              head_instance_id: str | None = None,
                              head_ip: str | None = None,
                              cost_cents: int | None = None) -> None:
        updates = ["status = ?"]
        params: list[Any] = [status]
        if head_instance_id is not None:
            updates.append("head_instance_id = ?")
            params.append(head_instance_id)
        if head_ip is not None:
            updates.append("head_ip = ?")
            params.append(head_ip)
        if cost_cents is not None:
            updates.append("cost_cents = ?")
            params.append(cost_cents)
        if status == "terminated":
            updates.append("terminated_at = ?")
            params.append(utcnow())
        params.append(cluster_id)
        sql = f"UPDATE clusters SET {', '.join(updates)} WHERE id = ?"
        self._execute(sql, tuple(params))

    _CLUSTER_FIELDS = frozenset({
        "status", "status_detail", "head_ip", "mesh_state", "mesh_error",
        "mesh_cidr", "terminated_at", "teardown_requested_at",
        "teardown_requested_by", "mesh_started_at", "mesh_checked_at",
        "mesh_report",
    })

    def update_cluster(self, cluster_id: str, **fields: Any) -> None:
        """Set named cluster columns (Phase 118). Unknown names raise, like
        update_launch: a typo must not become a silent no-op."""
        unknown = set(fields) - self._CLUSTER_FIELDS
        if unknown:
            raise ValueError(f"unknown cluster fields: {unknown}")
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(f"UPDATE clusters SET {cols} WHERE id = ?",
                      (*fields.values(), cluster_id))

    def request_cluster_teardown(self, cluster_id: str, by: str) -> None:
        """Stamp the FIRST teardown request; a retry keeps the original
        time and asker, which is when the cluster started coming down."""
        self._execute(
            """UPDATE clusters
                  SET teardown_requested_at = ?, teardown_requested_by = ?
                WHERE id = ? AND teardown_requested_at IS NULL""",
            (utcnow(), by, cluster_id))

    def withdraw_cluster_teardown(self, cluster_id: str,
                                  requested_at: str) -> bool:
        """Take back a teardown request that destroyed nothing: only the
        exact request `requested_at` names, so a later request (a user's)
        is never cleared by mistake. True when it was withdrawn."""
        cur = self._execute(
            """UPDATE clusters
                  SET teardown_requested_at = NULL,
                      teardown_requested_by = NULL
                WHERE id = ? AND teardown_requested_at = ?""",
            (cluster_id, requested_at))
        return cur.rowcount == 1

    _CLUSTER_NODE_FIELDS = frozenset({
        "status", "status_detail", "ip", "mesh_ip", "mesh_state",
        "mesh_error", "nccl_interface",
    })

    def update_cluster_node(self, cluster_id: str, launch_id: str,
                            **fields: Any) -> None:
        """Set named columns on one node, keyed by its launch id."""
        unknown = set(fields) - self._CLUSTER_NODE_FIELDS
        if unknown:
            raise ValueError(f"unknown cluster node fields: {unknown}")
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._execute(
            f"UPDATE cluster_nodes SET {cols} "
            f"WHERE cluster_id = ? AND instance_id = ?",
            (*fields.values(), cluster_id, launch_id))

    def update_cluster_node_status(self, cluster_id: str, instance_id: str,
                                   status: str, ip: str | None = None) -> None:
        # Kept for callers that write a node's status directly. Since
        # Phase 118 the column is the node's own status, shown as such by
        # get_cluster_nodes, and the cluster sweep keeps it current.
        if ip is not None:
            self._execute(
                "UPDATE cluster_nodes SET status = ?, ip = ? WHERE cluster_id = ? AND instance_id = ?",
                (status, ip, cluster_id, instance_id),
            )
        else:
            self._execute(
                "UPDATE cluster_nodes SET status = ? WHERE cluster_id = ? AND instance_id = ?",
                (status, cluster_id, instance_id),
            )

    def get_cluster(self, cluster_id: str) -> dict | None:
        row = self._execute("SELECT * FROM clusters WHERE id = ?", (cluster_id,)).fetchone()
        if not row:
            return None
        res = dict(row)
        # The mesh check's raw findings are served, parsed, by
        # GET /clusters/{id}/mesh (get_cluster_mesh_report); a JSON string
        # inside every cluster read would only be noise.
        res.pop("mesh_report", None)
        res["nodes"] = self.get_cluster_nodes(cluster_id)
        return res

    def list_clusters(self) -> list[dict]:
        rows = self._execute("SELECT * FROM clusters ORDER BY created_at DESC").fetchall()
        clusters = []
        for r in rows:
            c = dict(r)
            c.pop("mesh_report", None)
            c["nodes"] = self.get_cluster_nodes(c["id"])
            clusters.append(c)
        return clusters

    def get_cluster_mesh_report(self, cluster_id: str) -> dict | None:
        """The last mesh check's findings, parsed; None before any check
        (or for a report that cannot be read, which is not a finding)."""
        row = self._execute("SELECT mesh_report FROM clusters WHERE id = ?",
                            (cluster_id,)).fetchone()
        if not row or not row["mesh_report"]:
            return None
        try:
            report = json.loads(row["mesh_report"])
        except ValueError:
            return None
        return report if isinstance(report, dict) else None

    def mesh_cidrs_in_use(self, *, exclude_cluster_id: str) -> list[str]:
        """The mesh blocks other clusters that are not gone still hold, so
        a new cluster never gets one of them."""
        rows = self._execute(
            """SELECT mesh_cidr FROM clusters
                WHERE mesh_cidr IS NOT NULL AND id != ?
                  AND status NOT IN ('terminated', 'failed')""",
            (exclude_cluster_id,)).fetchall()
        return [r["mesh_cidr"] for r in rows]

    def live_cluster_ids(self) -> list[str]:
        """Clusters the reconcile sweep still has something to say about:
        every one that is not terminated, or failed by the pre-Phase-118
        rollback (whose nodes that rollback already took down)."""
        rows = self._execute(
            """SELECT id FROM clusters
                WHERE status NOT IN ('terminated', 'failed')
                ORDER BY created_at""").fetchall()
        return [r["id"] for r in rows]

    def cluster_node_for_launch(self, launch_id: str) -> dict | None:
        """The cluster node a launch row is, or None for a launch that is
        not part of any cluster (every single-instance launch)."""
        row = self._execute(
            """SELECT * FROM cluster_nodes WHERE instance_id = ?
                ORDER BY created_at DESC LIMIT 1""",
            (launch_id,)).fetchone()
        return dict(row) if row else None

    def live_cluster_members(self) -> list[dict]:
        """Every node of every cluster that is not terminated, joined to its
        launch row: one read for the idle sweep (Phase 118), which judges
        a cluster as one unit. Keys: cluster_id, launch_id, node_index,
        role, hostname, from the cluster row node_count and mesh_mode, and
        from the launch row launch_status, lambda_instance_id,
        connected_at, resolved_at, terminated_at, create_unconfirmed_at
        (all None when the launch row is missing)."""
        rows = self._execute(
            """SELECT n.cluster_id, n.instance_id AS launch_id,
                      n.node_index, n.role, n.hostname,
                      c.node_count, c.mesh_mode,
                      l.status AS launch_status, l.lambda_instance_id,
                      l.connected_at, l.resolved_at, l.terminated_at,
                      l.create_unconfirmed_at
                 FROM cluster_nodes n
                 JOIN clusters c ON c.id = n.cluster_id
                 LEFT JOIN launches l ON l.id = n.instance_id
                WHERE c.status != 'terminated'
                ORDER BY n.cluster_id, n.node_index""").fetchall()
        return [dict(r) for r in rows]

    def get_cluster_nodes(self, cluster_id: str) -> list[dict]:
        """A cluster's nodes, rank order, each with its launch's facts.

        A node's stored `instance_id` is its LAUNCH id, the stable key the
        dashboard uses from the moment the node is queued. Two things are
        resolved from the launch row on every read, so nothing has to keep
        them in step:

        - `lambda_instance_id`, the real cloud instance id (null until the
          node's create answers), which telemetry, SSH and terminate need;
        - `launch_status`, the launch row's own status.

        `status` is the NODE's status (Phase 118: booting | provisioning |
        active | failed | terminated, kept current by the cluster sweep).
        It used to be overwritten here with the launch status, which hid
        anything written to the column; both are now returned, named.
        `node_rank` is node_index under the name the cluster API uses:
        one value, two keys, never two numbers.
        """
        rows = self._execute(
            "SELECT * FROM cluster_nodes WHERE cluster_id = ? ORDER BY node_index",
            (cluster_id,),
        ).fetchall()
        nodes = []
        for r in rows:
            node = dict(r)
            node["node_rank"] = node["node_index"]
            launch = self.get_launch(node["instance_id"])
            node["lambda_instance_id"] = (launch or {}).get(
                "lambda_instance_id")
            node["launch_status"] = (launch or {}).get("status")
            nodes.append(node)
        return nodes

    # -- agent harness (Phase 119) ---------------------------------------------------
    #
    # app/harness/ is the only caller. Rows come back DECODED: JSON columns
    # are parsed and renamed without their _json suffix (tool_calls, usage,
    # meta, files_changed, gated_classes, mcp_servers) and the 0/1 flags are
    # bools, so no caller parses JSON itself and no caller sees two
    # spellings of one fact. tools_json is the exception on purpose: it is
    # the frozen tools array of the cached prefix, and decoding and
    # re-encoding it could change its bytes.

    # Session columns as a caller writes them (create_harness_session,
    # fork_harness_session): the decoded shape get_harness_session returns,
    # so a read row can be written back.
    HARNESS_SESSION_FIELDS = (
        "id", "title", "created_by", "workspace_kind", "workspace_root",
        "instance_id", "sandbox", "sandbox_image", "git_pin", "model_ref",
        "model_since_step", "status",
        "status_reason", "system_prompt", "tools_json", "system_prompt_hash", "tool_mode",
        "tool_mode_reason", "context_window", "context_window_source",
        "max_output_tokens", "temperature", "gated_classes", "mcp_servers",
        "manifold_ops", "parent_session_id", "forked_from_step",
        "token_budget", "tokens_used", "tokens_estimated", "spend_limit_usd",
        "last_prompt_tokens", "last_call_epoch", "last_error",
        "prefix_epoch", "steps_this_run", "run_seq", "created_at",
        "updated_at",
    )
    HARNESS_SESSION_REQUIRED = (
        "id", "title", "workspace_kind", "sandbox", "model_ref", "status",
        "system_prompt", "tools_json", "system_prompt_hash", "tool_mode",
        "max_output_tokens", "gated_classes", "mcp_servers",
    )
    # What update_harness_session may change. Left out on purpose: the
    # identity and the workspace (fixed at creation), the tool lists (frozen
    # into tools_json), and status / status_reason / run_seq, which only the
    # compare-and-set methods below write, so no caller can step around them.
    HARNESS_SESSION_UPDATABLE = (
        "title", "model_ref", "model_since_step", "system_prompt", "tools_json", "system_prompt_hash",
        "tool_mode", "tool_mode_reason", "context_window",
        "context_window_source", "max_output_tokens", "temperature",
        "token_budget", "tokens_used", "tokens_estimated", "spend_limit_usd",
        "last_prompt_tokens", "last_call_epoch", "last_error",
        "prefix_epoch", "steps_this_run",
    )
    HARNESS_CHECKPOINT_FIELDS = (
        "id", "session_id", "step_index", "git_ref", "base_commit",
        "commit_sha", "files_changed", "kind", "merged", "rolled_back_to",
        "under_way", "created_at",
    )

    # One INSERT allocates the step index inside the statement itself, so
    # two writers (threads, or a run and a route) can never be handed the
    # same number; the unique index on (session_id, step_index) backs it
    # up. Used for every turn row, including compaction copies.
    _INSERT_HARNESS_TURN = """
        INSERT INTO harness_turns
            (session_id, step_index, role, content, reasoning_content,
             tool_calls_json, tool_call_id, tool_name, usage_json,
             latency_ms, cached_tokens, meta_json, created_at)
        VALUES (?,
                (SELECT COALESCE(MAX(step_index), -1) + 1
                   FROM harness_turns WHERE session_id = ?),
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING *"""

    @staticmethod
    def _harness_marks(values: tuple) -> str:
        return ", ".join("?" for _ in values)

    @staticmethod
    def _check_harness_statuses(statuses, what: str) -> tuple[str, ...]:
        statuses = tuple(statuses)
        if not statuses:
            raise ValueError(f"{what} must name at least one status")
        unknown = set(statuses) - set(HARNESS_SESSION_STATUSES)
        if unknown:
            raise ValueError(f"unknown harness status(es) in {what}: "
                             f"{sorted(unknown)}")
        return statuses

    @classmethod
    def _harness_session_insert(cls, row: dict) -> tuple[str, tuple]:
        """The INSERT for one session row given in the decoded shape."""
        unknown = set(row) - set(cls.HARNESS_SESSION_FIELDS)
        if unknown:
            raise ValueError(f"unknown harness session field(s): {sorted(unknown)}")
        missing = [f for f in cls.HARNESS_SESSION_REQUIRED if row.get(f) is None]
        if missing:
            raise ValueError(f"harness session is missing: {missing}")
        if row["status"] not in HARNESS_SESSION_STATUSES:
            raise ValueError(f"unknown harness status {row['status']!r}")
        values = dict(row)
        values["gated_classes_json"] = json.dumps(list(values.pop("gated_classes")))
        values["mcp_servers_json"] = json.dumps(list(values.pop("mcp_servers")))
        if "git_pin" in values:
            pin = values.pop("git_pin")
            values["git_pin_json"] = json.dumps(pin) if pin is not None else None
        for flag in ("manifold_ops", "tokens_estimated"):
            if flag in values:
                values[flag] = 1 if values[flag] else 0
        now = utcnow()
        for stamp in ("created_at", "updated_at"):
            if not values.get(stamp):
                values[stamp] = now
        columns = tuple(values)
        sql = (f"INSERT INTO harness_sessions ({', '.join(columns)}) "
               f"VALUES ({cls._harness_marks(columns)})")
        return sql, tuple(values[c] for c in columns)

    @staticmethod
    def _harness_session_row(row) -> dict:
        out = dict(row)
        out["gated_classes"] = json.loads(out.pop("gated_classes_json"))
        out["mcp_servers"] = json.loads(out.pop("mcp_servers_json"))
        pin = out.pop("git_pin_json", None)
        out["git_pin"] = json.loads(pin) if pin else None
        out["manifold_ops"] = bool(out["manifold_ops"])
        out["tokens_estimated"] = bool(out["tokens_estimated"])
        return out

    @staticmethod
    def _harness_turn_row(row) -> dict:
        out = dict(row)
        calls = out.pop("tool_calls_json")
        out["tool_calls"] = json.loads(calls) if calls else None
        usage = out.pop("usage_json")
        out["usage"] = json.loads(usage) if usage is not None else None
        meta = out.pop("meta_json")
        out["meta"] = json.loads(meta) if meta else {}
        return out

    @staticmethod
    def _harness_checkpoint_row(row) -> dict:
        out = dict(row)
        files = out.pop("files_changed_json")
        out["files_changed"] = json.loads(files) if files is not None else None
        out["merged"] = json.loads(out.pop("merged_json") or "{}")
        out["under_way"] = json.loads(out.pop("under_way_json") or "null")
        return out

    @staticmethod
    def _harness_event_row(row) -> dict:
        out = dict(row)
        out["data"] = json.loads(out["data"])
        return out

    # sessions ------------------------------------------------------------------

    def create_harness_session(self, row: dict) -> None:
        sql, params = self._harness_session_insert(row)
        self._execute(sql, params)

    def get_harness_session(self, session_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return self._harness_session_row(row) if row else None

    def count_harness_sessions(self, *, include_local: bool = True) -> int:
        return self._execute(
            "SELECT COUNT(*) FROM harness_sessions"
            + ("" if include_local else " WHERE workspace_kind != 'local'")).fetchone()[0]

    def list_harness_sessions(self, limit: int | None = 100, *,
                              statuses: tuple[str, ...] | None = None,
                              include_local: bool = True) -> list[dict]:
        """Newest first. `limit=None` returns every row (restart recovery
        must see all of them); `statuses` filters on status."""
        sql = "SELECT * FROM harness_sessions WHERE 1"
        params: list[Any] = []
        if statuses is not None:
            statuses = self._check_harness_statuses(statuses, "statuses")
            sql += f" AND status IN ({self._harness_marks(statuses)})"
            params.extend(statuses)
        if not include_local:
            sql += " AND workspace_kind != 'local'"
        # created_at has one-second resolution; rowid breaks the tie in
        # insertion order so the list is stable.
        sql += " ORDER BY created_at DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._execute(sql, tuple(params)).fetchall()
        return [self._harness_session_row(r) for r in rows]

    def update_harness_session(self, session_id: str, **fields: Any) -> None:
        unknown = set(fields) - set(self.HARNESS_SESSION_UPDATABLE)
        if unknown:
            raise ValueError(f"not updatable harness session field(s): "
                             f"{sorted(unknown)}")
        values = dict(fields)
        if "tokens_estimated" in values:
            values["tokens_estimated"] = 1 if values["tokens_estimated"] else 0
        values["updated_at"] = utcnow()
        cols = ", ".join(f"{k} = ?" for k in values)
        self._execute(
            f"UPDATE harness_sessions SET {cols} WHERE id = ?",
            (*values.values(), session_id),
        )

    def set_harness_status(self, session_id: str, status: str,
                           reason: str | None = None, *,
                           only_if: tuple[str, ...] | None = None,
                           run_seq: int | None = None) -> bool:
        """Set status and status_reason. With `only_if` it is a
        compare-and-set on the current status, and with `run_seq` also on
        the run that is writing: False means the row had moved on (or does
        not exist) and nothing was written."""
        if status not in HARNESS_SESSION_STATUSES:
            raise ValueError(f"unknown harness status {status!r}")
        sql = ("UPDATE harness_sessions SET status = ?, status_reason = ?, "
               "updated_at = ? WHERE id = ?")
        params: list[Any] = [status, reason, utcnow(), session_id]
        if only_if is not None:
            only_if = self._check_harness_statuses(only_if, "only_if")
            sql += f" AND status IN ({self._harness_marks(only_if)})"
            params.extend(only_if)
        if run_seq is not None:
            sql += " AND run_seq = ?"
            params.append(run_seq)
        return self._execute(sql, tuple(params)).rowcount > 0

    def start_harness_run(self, session_id: str,
                          from_statuses: tuple[str, ...]) -> int | None:
        """Claim the session for a new run: status -> running, run_seq + 1,
        steps_this_run -> 0, status_reason and last_error cleared (they were
        about the run before), in ONE compare-and-set.
        Returns the new run_seq, or None when the session was not in one of
        `from_statuses` (another run holds it, or it is gone)."""
        from_statuses = self._check_harness_statuses(from_statuses,
                                                     "from_statuses")
        if {"running", "waiting_approval"} & set(from_statuses):
            # A run may only start from rest; allowing these would let two
            # run loops own one session.
            raise ValueError("a run cannot start from running or waiting_approval")
        rows = self._execute(
            f"""UPDATE harness_sessions
                   SET status = 'running', status_reason = NULL,
                       last_error = NULL,
                       run_seq = run_seq + 1, steps_this_run = 0,
                       updated_at = ?
                 WHERE id = ? AND status IN ({self._harness_marks(from_statuses)})
             RETURNING run_seq""",
            (utcnow(), session_id, *from_statuses),
        ).fetchall()
        return rows[0]["run_seq"] if rows else None

    def fail_harness_run_if_current(self, session_id: str, run_seq: int,
                                    reason: str) -> bool:
        """The run loop's last-resort write (its `finally`): mark the
        session failed, but only if THIS run still owns it and left it
        running or waiting. A run that already wrote its own terminal
        status, or that a newer run has replaced, is left alone."""
        cur = self._execute(
            """UPDATE harness_sessions
                  SET status = 'failed', status_reason = ?, last_error = ?,
                      updated_at = ?
                WHERE id = ? AND run_seq = ?
                  AND status IN ('running', 'waiting_approval')""",
            (reason, reason, utcnow(), session_id, run_seq),
        )
        return cur.rowcount > 0

    # turns ---------------------------------------------------------------------

    def add_harness_turn(self, session_id: str, role: str, *,
                         content: str | None = None,
                         reasoning_content: str | None = None,
                         tool_calls: list[dict] | None = None,
                         tool_call_id: str | None = None,
                         tool_name: str | None = None,
                         usage: dict | None = None,
                         latency_ms: int | None = None,
                         cached_tokens: int | None = None,
                         meta: dict | None = None,
                         at: str | None = None) -> dict:
        """Append one turn and return it decoded, with its step_index.
        `at` is for the demo's invented session; a real turn takes the clock.
        An empty tool_calls list is stored as NULL (one spelling of "no
        calls"); usage None means the server reported none."""
        if role not in HARNESS_TURN_ROLES:
            raise ValueError(f"unknown harness turn role {role!r}")
        rows = self._execute(
            self._INSERT_HARNESS_TURN,
            (session_id, session_id, role, content, reasoning_content,
             json.dumps(tool_calls) if tool_calls else None,
             tool_call_id, tool_name,
             json.dumps(usage) if usage is not None else None,
             latency_ms, cached_tokens,
             json.dumps(meta) if meta else None, at or utcnow()),
        ).fetchall()
        return self._harness_turn_row(rows[0])

    def list_harness_turns(self, session_id: str, *,
                           after_step: int | None = None,
                           through_step: int | None = None) -> list[dict]:
        sql = "SELECT * FROM harness_turns WHERE session_id = ?"
        params: list[Any] = [session_id]
        if after_step is not None:
            sql += " AND step_index > ?"
            params.append(after_step)
        if through_step is not None:
            sql += " AND step_index <= ?"
            params.append(through_step)
        sql += " ORDER BY step_index"
        rows = self._execute(sql, tuple(params)).fetchall()
        return [self._harness_turn_row(r) for r in rows]

    def update_harness_turn_meta(self, turn_id: int, meta: dict) -> None:
        """Merge `meta` into a turn's meta. The read and the write happen
        under one hold of the lock, so two merges cannot lose each other's
        keys. Raises LookupError for an unknown turn."""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_json FROM harness_turns WHERE id = ?", (turn_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"harness turn {turn_id} not found")
            merged = json.loads(row["meta_json"]) if row["meta_json"] else {}
            merged.update(meta)
            self._conn.execute(
                "UPDATE harness_turns SET meta_json = ? WHERE id = ?",
                (json.dumps(merged), turn_id),
            )
            self._conn.commit()

    def add_harness_compaction(self, session_id: str, content: str,
                               meta: dict, copy_turn_ids: list[int], *,
                               overrides: dict[int, dict] | None = None
                               ) -> dict:
        """Write a compaction in ONE transaction, or nothing at all:

        1. a `compaction` turn holding the summary (`content`, `meta`);
        2. a copy of each turn in `copy_turn_ids` after it, in their
           original step order, with meta.copied_from_step = the source's
           step_index (everything else copied as is);
        3. prefix_epoch + 1 on the session, with last_prompt_tokens and
           last_call_epoch cleared: the last reported prompt size described
           the context before this compaction, not after it.

        A crash part way would otherwise leave a summary with half its kept
        tail, and the model would silently lose the newest turns.

        `overrides` maps a copied turn's id to {"content": ..., "meta":
        {...}}: the content the copy carries instead (a kept tool result
        re-rendered in its spilled form) and meta keys merged over the
        source's. Returns the compaction turn, decoded.
        """
        ids = list(copy_turn_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("copy_turn_ids names a turn more than once")
        overrides = overrides or {}
        stray = set(overrides) - set(ids)
        if stray:
            raise ValueError(f"overrides for turns not being copied: {sorted(stray)}")
        for turn_id, override in overrides.items():
            extra = set(override) - {"content", "meta"}
            if extra:
                raise ValueError(f"override for turn {turn_id} may set only "
                                 f"content and meta, not {sorted(extra)}")
        now = utcnow()
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                compaction = self._conn.execute(
                    self._INSERT_HARNESS_TURN,
                    (session_id, session_id, "compaction", content, None,
                     None, None, None, None, None, None,
                     json.dumps(meta) if meta else None, now),
                ).fetchall()[0]
                sources = []
                for turn_id in ids:
                    source = self._conn.execute(
                        "SELECT * FROM harness_turns WHERE id = ? AND session_id = ?",
                        (turn_id, session_id),
                    ).fetchone()
                    if source is None:
                        raise ValueError(f"turn {turn_id} is not a turn of "
                                         f"session {session_id}")
                    sources.append(source)
                for source in sorted(sources, key=lambda r: r["step_index"]):
                    override = overrides.get(source["id"], {})
                    copy_meta = (json.loads(source["meta_json"])
                                 if source["meta_json"] else {})
                    copy_meta.update(override.get("meta") or {})
                    copy_meta["copied_from_step"] = source["step_index"]
                    copy_content = (override["content"] if "content" in override
                                    else source["content"])
                    self._conn.execute(
                        self._INSERT_HARNESS_TURN,
                        (session_id, session_id, source["role"], copy_content,
                         source["reasoning_content"], source["tool_calls_json"],
                         source["tool_call_id"], source["tool_name"],
                         source["usage_json"], source["latency_ms"],
                         source["cached_tokens"], json.dumps(copy_meta), now),
                    ).fetchall()
                bumped = self._conn.execute(
                    """UPDATE harness_sessions
                          SET prefix_epoch = prefix_epoch + 1,
                              last_prompt_tokens = NULL,
                              last_call_epoch = NULL, updated_at = ?
                        WHERE id = ?""",
                    (now, session_id),
                ).rowcount
                if bumped != 1:
                    raise LookupError(f"harness session {session_id} not found")
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self._harness_turn_row(compaction)

    # checkpoints ---------------------------------------------------------------

    def add_harness_checkpoint(self, row: dict) -> None:
        unknown = set(row) - set(self.HARNESS_CHECKPOINT_FIELDS)
        if unknown:
            raise ValueError(f"unknown harness checkpoint field(s): {sorted(unknown)}")
        missing = [f for f in ("id", "session_id", "step_index", "git_ref",
                               "commit_sha", "kind") if row.get(f) is None]
        if missing:
            raise ValueError(f"harness checkpoint is missing: {missing}")
        if row["kind"] not in HARNESS_CHECKPOINT_KINDS:
            raise ValueError(f"unknown checkpoint kind {row['kind']!r}")
        files = row.get("files_changed")
        self._execute(
            """INSERT INTO harness_checkpoints
                   (id, session_id, step_index, git_ref, base_commit,
                    commit_sha, files_changed_json, kind, merged_json,
                    rolled_back_to, under_way_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (row["id"], row["session_id"], row["step_index"], row["git_ref"],
             row.get("base_commit"), row["commit_sha"],
             json.dumps(files) if files is not None else None,
             row["kind"], json.dumps(row.get("merged") or {}, sort_keys=True),
             row.get("rolled_back_to"),
             json.dumps(row["under_way"]) if row.get("under_way") else None,
             row.get("created_at") or utcnow()),
        )

    def end_harness_checkpoint(self, checkpoint_id: str, *,
                               rolled_back_to: str | None = None) -> None:
        """What this checkpoint was saved for is over (or was cut short)."""
        self._execute("UPDATE harness_checkpoints SET under_way_json = NULL, "
                      "rolled_back_to = ? WHERE id = ?", (rolled_back_to, checkpoint_id))

    def harness_checkpoints_under_way(self) -> list[dict]:
        """Those whose rollback or merge has not ended, the oldest first."""
        rows = self._execute("SELECT * FROM harness_checkpoints WHERE under_way_json "
                             "IS NOT NULL ORDER BY created_at, rowid").fetchall()
        return [self._harness_checkpoint_row(r) for r in rows]

    def list_harness_checkpoints(self, session_id: str) -> list[dict]:
        rows = self._execute(
            """SELECT * FROM harness_checkpoints WHERE session_id = ?
               ORDER BY step_index, created_at, rowid""",
            (session_id,),
        ).fetchall()
        return [self._harness_checkpoint_row(r) for r in rows]

    def get_harness_checkpoint(self, checkpoint_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_checkpoints WHERE id = ?", (checkpoint_id,)
        ).fetchone()
        return self._harness_checkpoint_row(row) if row else None

    # events --------------------------------------------------------------------

    def add_harness_event(self, session_id: str, kind: str, data: dict) -> int:
        rows = self._execute(
            """INSERT INTO harness_events (session_id, at, kind, data)
               VALUES (?, ?, ?, ?) RETURNING id""",
            (session_id, utcnow(), kind, json.dumps(data)),
        ).fetchall()
        return rows[0]["id"]

    def harness_events_after(self, session_id: str, after_id: int = 0,
                             limit: int = 500, *,
                             streamed_text: bool = True) -> list[dict]:
        """The session's events after `after_id`, oldest first.
        streamed_text=False leaves out the pieces of a reply, or of a
        command's output, that is still being written."""
        left_out = () if streamed_text else HARNESS_DELTA_KINDS
        rows = self._execute(
            f"""SELECT * FROM harness_events WHERE session_id = ? AND id > ?
                   AND kind NOT IN ({self._harness_marks(left_out)})
                 ORDER BY id LIMIT ?""",
            (session_id, after_id, *left_out, limit),
        ).fetchall()
        return [self._harness_event_row(r) for r in rows]

    def harness_events_by_kind(self, session_id: str,
                               kinds: tuple[str, ...]) -> list[dict]:
        """Every event of these kinds for the session, oldest first (no
        limit: restart repair must see the whole tool_started record)."""
        kinds = tuple(kinds)
        if not kinds:
            return []
        rows = self._execute(
            f"""SELECT * FROM harness_events
                 WHERE session_id = ? AND kind IN ({self._harness_marks(kinds)})
                 ORDER BY id""",
            (session_id, *kinds),
        ).fetchall()
        return [self._harness_event_row(r) for r in rows]

    def prune_harness_deltas(self, session_id: str, through_id: int) -> int:
        """Delete the session's streamed-text rows up to `through_id`. Only
        HARNESS_DELTA_KINDS rows are ever deleted; every other event is
        permanent history."""
        cur = self._execute(
            f"""DELETE FROM harness_events
                 WHERE session_id = ? AND id <= ?
                   AND kind IN ({self._harness_marks(HARNESS_DELTA_KINDS)})""",
            (session_id, through_id, *HARNESS_DELTA_KINDS),
        )
        return cur.rowcount

    # inbox ---------------------------------------------------------------------

    def add_harness_inbox(self, session_id: str, content: str, *,
                          kind: str = "user",
                          created_by: str | None = None) -> int:
        if kind not in HARNESS_INBOX_KINDS:
            raise ValueError(f"unknown harness inbox kind {kind!r}")
        rows = self._execute(
            """INSERT INTO harness_inbox
                   (session_id, content, kind, created_by, created_at)
               VALUES (?, ?, ?, ?, ?) RETURNING id""",
            (session_id, content, kind, created_by, utcnow()),
        ).fetchall()
        return rows[0]["id"]

    def take_harness_inbox(self, session_id: str) -> list[dict]:
        """Mark every unconsumed message consumed and return those rows,
        oldest first. One UPDATE, so a message is taken exactly once even
        when two callers race: each row goes to whichever statement
        reaches it first."""
        rows = self._execute(
            """UPDATE harness_inbox SET consumed_at = ?
                WHERE session_id = ? AND consumed_at IS NULL
            RETURNING *""",
            (utcnow(), session_id),
        ).fetchall()
        # RETURNING order is not defined by SQLite: sort into arrival order.
        return sorted((dict(r) for r in rows), key=lambda r: r["id"])

    def pending_harness_inbox(self, session_id: str) -> int:
        row = self._execute(
            """SELECT COUNT(*) AS n FROM harness_inbox
                WHERE session_id = ? AND consumed_at IS NULL""",
            (session_id,),
        ).fetchone()
        return row["n"]

    # fork and approvals ----------------------------------------------------------

    def fork_harness_session(self, src_id: str, new_row: dict,
                             through_step: int) -> None:
        """Create `new_row` as a fork of `src_id` in ONE transaction: the
        new session, a copy of every turn with step_index <= through_step
        (step_index, meta, usage, timestamps and all kept), and a copy of
        each checkpoint row at or before that step (new ids, the same git
        ref and commit), so the fork can roll back to them. Choosing a
        coherent through_step is the caller's job (HarnessStore.fork)."""
        sql, params = self._harness_session_insert(new_row)
        new_id = new_row["id"]
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                if self._conn.execute(
                        "SELECT 1 FROM harness_sessions WHERE id = ?",
                        (src_id,)).fetchone() is None:
                    raise LookupError(f"harness session {src_id} not found")
                self._conn.execute(sql, params)
                self._conn.execute(
                    """INSERT INTO harness_turns
                           (session_id, step_index, role, content,
                            reasoning_content, tool_calls_json, tool_call_id,
                            tool_name, usage_json, latency_ms, cached_tokens,
                            meta_json, created_at)
                       SELECT ?, step_index, role, content,
                              reasoning_content, tool_calls_json, tool_call_id,
                              tool_name, usage_json, latency_ms, cached_tokens,
                              meta_json, created_at
                         FROM harness_turns
                        WHERE session_id = ? AND step_index <= ?
                        ORDER BY step_index""",
                    (new_id, src_id, through_step),
                )
                checkpoints = self._conn.execute(
                    """SELECT * FROM harness_checkpoints
                        WHERE session_id = ? AND step_index <= ?
                        ORDER BY step_index, created_at, rowid""",
                    (src_id, through_step),
                ).fetchall()
                named = {c["id"]: f"ckpt_{uuid.uuid4().hex[:12]}" for c in checkpoints}
                for ckpt in checkpoints:
                    self._conn.execute(
                        """INSERT INTO harness_checkpoints
                               (id, session_id, step_index, git_ref,
                                base_commit, commit_sha, files_changed_json,
                                kind, merged_json, rolled_back_to, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (named[ckpt["id"]], new_id,
                         ckpt["step_index"], ckpt["git_ref"],
                         ckpt["base_commit"], ckpt["commit_sha"],
                         ckpt["files_changed_json"], ckpt["kind"],
                         ckpt["merged_json"], named.get(ckpt["rolled_back_to"]),
                         ckpt["created_at"]),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def expire_harness_approvals(self, session_id: str) -> int:
        """Expire the session's pending approval cards (they belong to a
        run that can no longer act on a decision). Returns how many."""
        return self.expire_approvals(f"harness:{session_id}")

    # command allows (Phase 126) ------------------------------------------------

    def add_harness_command_allow(self, session_id: str, *, command: str, cwd: str,
                                  sandbox: str, approval_id: str,
                                  granted_by: str) -> dict:
        """Record that this exact command may run in this session without
        asking again. Returns the row. There is one row per command, folder
        and sandbox: allowing the same one again keeps its id and records
        the new approval, person and time. (It asks again although a row
        exists when the key that granted it was revoked; the newer grant
        must then count, not the dead one.)"""
        self._execute(
            """INSERT INTO harness_command_allows
                   (id, session_id, command, cwd, sandbox, approval_id,
                    granted_by, granted_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (session_id, command, cwd, sandbox) DO UPDATE SET
                   approval_id = excluded.approval_id,
                   granted_by = excluded.granted_by,
                   granted_at = excluded.granted_at""",
            ("allow_" + uuid.uuid4().hex[:12], session_id, command, cwd, sandbox,
             approval_id, granted_by, utcnow()),
        )
        row = self._execute(
            """SELECT * FROM harness_command_allows
               WHERE session_id = ? AND command = ? AND cwd = ? AND sandbox = ?""",
            (session_id, command, cwd, sandbox),
        ).fetchone()
        return dict(row)

    def list_harness_command_allows(self, session_id: str) -> list[dict]:
        """The session's allowed commands, oldest first."""
        rows = self._execute(
            """SELECT * FROM harness_command_allows WHERE session_id = ?
               ORDER BY granted_at, rowid""",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_harness_command_allow(self, session_id: str, allow_id: str) -> bool:
        """Revoke one allow. False when the session has no such row."""
        cur = self._execute(
            "DELETE FROM harness_command_allows WHERE session_id = ? AND id = ?",
            (session_id, allow_id),
        )
        return cur.rowcount > 0

    # -- agent_contexts (Phase 120: durable shared swarm context) -----------------

    @staticmethod
    def _decode_agent_context(row: dict) -> dict:
        return {
            "session_id": row["session_id"],
            "protocol": row["protocol"],
            "owner": row["owner"],
            "version": int(row["version"]),
            "workspace_environment": json.loads(row["workspace_environment_json"] or "{}"),
            "active_gpu_connections": json.loads(row["active_gpu_connections_json"] or "{}"),
            "task_graphs": json.loads(row["task_graphs_json"] or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_seen_epoch": float(row["last_seen_epoch"]),
        }

    def get_agent_context(self, session_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM agent_contexts WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return self._decode_agent_context(dict(row)) if row else None

    def upsert_agent_context(
        self,
        session_id: str,
        *,
        protocol: str | None = None,
        owner: str | None = None,
        workspace_environment: dict | None = None,
        active_gpu_connections: dict | None = None,
        task_graphs: dict | None = None,
        last_seen_epoch: float,
        version: int = 1,
    ) -> dict:
        now = utcnow()
        we = json.dumps(workspace_environment or {}, sort_keys=True)
        ag = json.dumps(active_gpu_connections or {}, sort_keys=True)
        tg = json.dumps(task_graphs or {}, sort_keys=True)
        self._execute(
            """INSERT INTO agent_contexts (
                   session_id, protocol, owner, version,
                   workspace_environment_json, active_gpu_connections_json,
                   task_graphs_json, created_at, updated_at, last_seen_epoch
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET
                   protocol = excluded.protocol,
                   owner = excluded.owner,
                   version = excluded.version,
                   workspace_environment_json = excluded.workspace_environment_json,
                   active_gpu_connections_json = excluded.active_gpu_connections_json,
                   task_graphs_json = excluded.task_graphs_json,
                   updated_at = excluded.updated_at,
                   last_seen_epoch = excluded.last_seen_epoch""",
            (session_id, protocol, owner, version, we, ag, tg, now, now,
             float(last_seen_epoch)),
        )
        return self.get_agent_context(session_id)

    def touch_agent_context(self, session_id: str, last_seen_epoch: float) -> None:
        self._execute(
            "UPDATE agent_contexts SET last_seen_epoch = ? WHERE session_id = ?",
            (float(last_seen_epoch), session_id),
        )

    def update_agent_context_cas(
        self,
        session_id: str,
        updates: dict,
        *,
        last_seen_epoch: float,
        expected_version: int | None = None,
    ) -> tuple[dict | None, bool]:
        """Atomically merge the three non-secret sections and bump `version`.
        Returns (updated_row, version_conflict). (None, False) when missing."""
        now = utcnow()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_contexts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None, False
            current = self._decode_agent_context(dict(row))
            if expected_version is not None and current["version"] != expected_version:
                return current, True
            we = dict(current["workspace_environment"])
            ag = dict(current["active_gpu_connections"])
            tg = dict(current["task_graphs"])
            if isinstance(updates.get("workspace_environment"), dict):
                we.update(updates["workspace_environment"])
            if isinstance(updates.get("active_gpu_connections"), dict):
                ag.update(updates["active_gpu_connections"])
            if isinstance(updates.get("task_graphs"), dict):
                tg.update(updates["task_graphs"])
            new_version = current["version"] + 1
            self._conn.execute(
                """UPDATE agent_contexts
                      SET version = ?,
                          workspace_environment_json = ?,
                          active_gpu_connections_json = ?,
                          task_graphs_json = ?,
                          updated_at = ?,
                          last_seen_epoch = ?
                    WHERE session_id = ?""",
                (new_version,
                 json.dumps(we, sort_keys=True),
                 json.dumps(ag, sort_keys=True),
                 json.dumps(tg, sort_keys=True),
                 now, float(last_seen_epoch), session_id),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM agent_contexts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._decode_agent_context(dict(updated)), False

    def purge_expired_agent_contexts(self, cutoff_epoch: float) -> int:
        cur = self._execute(
            "DELETE FROM agent_contexts WHERE last_seen_epoch <= ?",
            (float(cutoff_epoch),),
        )
        return cur.rowcount

    def evict_oldest_agent_contexts(self, keep_max: int) -> int:
        """Delete the least-recently-seen rows when the table holds >= keep_max."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id FROM agent_contexts ORDER BY last_seen_epoch ASC"
            ).fetchall()
            excess = len(rows) - max(0, keep_max)
            if excess <= 0:
                return 0
            to_drop = [r["session_id"] for r in rows[:excess]]
            placeholders = ",".join("?" for _ in to_drop)
            cur = self._conn.execute(
                f"DELETE FROM agent_contexts WHERE session_id IN ({placeholders})",
                to_drop,
            )
            self._conn.commit()
            return cur.rowcount

    # -- harness_subagents (Phase 120: multi-agent swarm topology) ----------------

    def create_harness_subagent(self, row: dict) -> dict:
        now = utcnow()
        self._execute(
            """INSERT INTO harness_subagents (
                   session_id, parent_session_id, root_session_id, depth, role,
                   workspace_mode, worktree_path, base_commit, worktree_state,
                   lora_name, lora_path, max_steps, created_at, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["session_id"],
                row["parent_session_id"],
                row["root_session_id"],
                int(row.get("depth", 1)),
                row["role"],
                row["workspace_mode"],
                row.get("worktree_path"),
                row.get("base_commit"),
                row.get("worktree_state", "none"),
                row.get("lora_name"),
                row.get("lora_path"),
                row.get("max_steps"),
                now,
                now,
            ),
        )
        return self.get_harness_subagent(row["session_id"])

    def get_harness_subagent(self, session_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_subagents WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def list_harness_subagents(
        self,
        *,
        parent_session_id: str | None = None,
        root_session_id: str | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list = []
        if parent_session_id is not None:
            clauses.append("parent_session_id = ?")
            params.append(parent_session_id)
        if root_session_id is not None:
            clauses.append("root_session_id = ?")
            params.append(root_session_id)
        sql = "SELECT * FROM harness_subagents"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC, rowid ASC"
        return [dict(r) for r in self._execute(sql, tuple(params)).fetchall()]

    def merged_harness_subagents(self) -> list[dict]:
        """The helpers that still have a copy and whose work counts as
        merged, each with its coordinator's workspace (the folder it was
        merged into)."""
        return [dict(r) for r in self._execute(
            """SELECT sub.session_id AS helper, sub.integrated_commit,
                      parent.id, parent.workspace_kind, parent.workspace_root,
                      parent.instance_id
                 FROM harness_subagents sub
                 JOIN harness_sessions parent ON parent.id = sub.parent_session_id
                WHERE sub.integrated_commit IS NOT NULL
                  AND sub.worktree_state != 'cleaned'
                ORDER BY sub.rowid""").fetchall()]

    def update_harness_subagent(self, session_id: str, **fields) -> dict | None:
        allowed = {"worktree_state", "worktree_path", "base_commit",
                   "integrated_commit", "saved_commit",
                   "lora_name", "lora_path", "max_steps"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_harness_subagent(session_id)
        updates["updated_at"] = utcnow()
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [session_id]
        self._execute(
            f"UPDATE harness_subagents SET {cols} WHERE session_id = ?",
            tuple(params),
        )
        return self.get_harness_subagent(session_id)

    def count_active_harness_subagents(
        self, *, root_session_id: str | None = None
    ) -> int:
        sql = """SELECT COUNT(*) AS n
                   FROM harness_subagents sub
                   JOIN harness_sessions s ON s.id = sub.session_id
                  WHERE s.status IN ('running', 'waiting_approval')"""
        params: list = []
        if root_session_id is not None:
            sql += " AND sub.root_session_id = ?"
            params.append(root_session_id)
        row = self._execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row else 0

    # -- Phase 121: hybrid local <-> cloud-GPU tier escalation policies ----------

    @staticmethod
    def _tier_policy_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        d["require_approval"] = bool(d["require_approval"])
        d["next_turn_escalated"] = bool(d["next_turn_escalated"])
        return d

    def get_harness_tier_policy(self, session_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_tier_policies WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return self._tier_policy_row(row)

    def upsert_harness_tier_policy(self, row: dict) -> dict:
        now = utcnow()
        self._execute(
            """INSERT INTO harness_tier_policies (
                   session_id, fast_model, deep_model,
                   auto_escalate_after_failures, max_escalations,
                   require_approval, escalations_used, consecutive_failures,
                   next_turn_escalated, pending_reason, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET
                   fast_model = excluded.fast_model,
                   deep_model = excluded.deep_model,
                   auto_escalate_after_failures = excluded.auto_escalate_after_failures,
                   max_escalations = excluded.max_escalations,
                   require_approval = excluded.require_approval,
                   updated_at = excluded.updated_at""",
            (
                row["session_id"],
                row["fast_model"],
                row["deep_model"],
                int(row.get("auto_escalate_after_failures", 2)),
                int(row.get("max_escalations", 5)),
                1 if row.get("require_approval") else 0,
                int(row.get("escalations_used", 0)),
                int(row.get("consecutive_failures", 0)),
                1 if row.get("next_turn_escalated") else 0,
                row.get("pending_reason"),
                now,
            ),
        )
        return self.get_harness_tier_policy(row["session_id"])

    def update_harness_tier_policy(self, session_id: str, **fields) -> dict | None:
        allowed = {
            "fast_model", "deep_model", "auto_escalate_after_failures",
            "max_escalations", "require_approval", "escalations_used",
            "consecutive_failures", "next_turn_escalated", "pending_reason",
        }
        updates: dict = {}
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("require_approval", "next_turn_escalated"):
                updates[k] = 1 if v else 0
            else:
                updates[k] = v
        if not updates:
            return self.get_harness_tier_policy(session_id)
        updates["updated_at"] = utcnow()
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [session_id]
        self._execute(
            f"UPDATE harness_tier_policies SET {cols} WHERE session_id = ?",
            tuple(params),
        )
        return self.get_harness_tier_policy(session_id)

    def delete_harness_tier_policy(self, session_id: str) -> bool:
        cur = self._execute(
            "DELETE FROM harness_tier_policies WHERE session_id = ?",
            (session_id,),
        )
        return cur.rowcount > 0

    # -- Phase 123: append-only Agent Run Capsules & shootout evals -------------

    @staticmethod
    def _agent_capsule_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        vp = d.get("verification_passed")
        d["verification_passed"] = None if vp is None else bool(vp)
        d["serving_recipe"] = json.loads(d.pop("serving_recipe_json") or "{}")
        d["trajectory"] = json.loads(d.pop("trajectory_json") or "[]")
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        return d

    def insert_agent_capsule(self, row: dict) -> dict:
        """Append-only insert of a sealed Agent Run Capsule (never updated)."""
        vp = row.get("verification_passed")
        vp_sql = None if vp is None else (1 if vp else 0)
        self._execute(
            """INSERT INTO agent_capsules (
                   id, schema_version, created_at, created_by, session_id,
                   parent_capsule_id, eval_id, candidate_label, workspace_kind,
                   workspace_git_commit, goal_prompt, model_ref, resolved_model,
                   hf_commit_sha, serving_recipe_json, trajectory_json,
                   final_git_patch, verification_command, verification_passed,
                   metrics_json, capsule_sha256
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["id"],
                int(row.get("schema_version", 1)),
                row["created_at"],
                row.get("created_by"),
                row["session_id"],
                row.get("parent_capsule_id"),
                row.get("eval_id"),
                row.get("candidate_label"),
                row.get("workspace_kind", "none"),
                row.get("workspace_git_commit"),
                row["goal_prompt"],
                row["model_ref"],
                row.get("resolved_model"),
                row.get("hf_commit_sha"),
                json.dumps(row.get("serving_recipe") or {}, sort_keys=True, ensure_ascii=False),
                json.dumps(row.get("trajectory") or [], sort_keys=True, ensure_ascii=False),
                row.get("final_git_patch"),
                row.get("verification_command"),
                vp_sql,
                json.dumps(row.get("metrics") or {}, sort_keys=True, ensure_ascii=False),
                row["capsule_sha256"],
            ),
        )
        return self.get_agent_capsule(row["id"])

    def get_agent_capsule(self, capsule_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM agent_capsules WHERE id = ?",
            (capsule_id,),
        ).fetchone()
        return self._agent_capsule_row(row)

    def agent_capsule_metrics(self, eval_id: str) -> dict[str, dict]:
        """What was measured in each run of a comparison, by capsule id.
        Without the trajectories, which are nearly all of a capsule."""
        rows = self._execute(
            "SELECT id, metrics_json FROM agent_capsules WHERE eval_id = ?",
            (eval_id,)).fetchall()
        return {r["id"]: json.loads(r["metrics_json"] or "{}") for r in rows}

    def list_agent_capsule_ids(
        self,
        *,
        session_id: str | None = None,
        eval_id: str | None = None,
        include_local: bool = True,
        limit: int = 100,
    ) -> list[str]:
        """Newest first. Only the ids: a capsule can be megabytes, so whoever
        needs many of them reads one after the other."""
        where, params = self._which_agent_capsules(session_id, eval_id, include_local)
        rows = self._execute(
            f"SELECT id FROM agent_capsules {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (*params, max(1, min(int(limit), 500)))).fetchall()
        return [r["id"] for r in rows]

    def count_agent_capsules(self, *, session_id: str | None = None, eval_id: str | None = None,
                             include_local: bool = True) -> int:
        where, params = self._which_agent_capsules(session_id, eval_id, include_local)
        return self._execute(
            f"SELECT COUNT(*) FROM agent_capsules {where}", tuple(params)).fetchone()[0]

    @staticmethod
    def _which_agent_capsules(session_id: str | None, eval_id: str | None,
                              include_local: bool) -> tuple[str, list]:
        clauses: list[str] = []
        params: list = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if eval_id is not None:
            clauses.append("eval_id = ?")
            params.append(eval_id)
        if not include_local:
            clauses.append("workspace_kind != 'local'")
        return ("WHERE " + " AND ".join(clauses) if clauses else ""), params

    @staticmethod
    def _eval_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        for name in ("tasks", "candidates", "baselines"):
            d[name] = json.loads(d.pop(f"{name}_json") or "[]")
        # None: a comparison from before phase 134, which did not record it.
        missing = d.pop("not_copied_json")
        d["not_copied"] = None if missing is None else json.loads(missing)
        return d

    @staticmethod
    def _eval_run_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        vp = d.get("verification_passed")
        d["verification_passed"] = None if vp is None else bool(vp)
        return d

    def create_harness_eval(self, row: dict) -> dict:
        self._execute(
            """INSERT INTO harness_evals (
                   id, name, created_at, created_by, status, workspace_root,
                   max_steps_per_task, budget_usd_cap, tasks_json,
                   candidates_json, base_commit, not_copied_json, error, finished_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["id"],
                row["name"],
                row.get("created_at") or utcnow(),
                row.get("created_by"),
                row.get("status", "running"),
                row["workspace_root"],
                int(row.get("max_steps_per_task", 12)),
                row.get("budget_usd_cap"),
                json.dumps(row.get("tasks") or [], sort_keys=True, ensure_ascii=False),
                json.dumps(row.get("candidates") or [], sort_keys=True, ensure_ascii=False),
                row.get("base_commit"),
                json.dumps(row.get("not_copied") or [], sort_keys=True),
                row.get("error"),
                row.get("finished_at"),
            ),
        )
        return self.get_harness_eval(row["id"])

    def get_harness_eval(self, eval_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_evals WHERE id = ?",
            (eval_id,),
        ).fetchone()
        return self._eval_row(row)

    def count_harness_evals(self) -> int:
        return self._execute("SELECT COUNT(*) FROM harness_evals").fetchone()[0]

    def list_harness_evals(self, *, limit: int = 50) -> list[dict]:
        rows = self._execute(
            "SELECT * FROM harness_evals ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        ).fetchall()
        return [self._eval_row(r) for r in rows]

    def update_harness_eval(self, eval_id: str, **fields) -> dict | None:
        allowed = {"status", "error", "finished_at"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "baselines" in fields:
            updates["baselines_json"] = json.dumps(fields["baselines"], sort_keys=True)
        if not updates:
            return self.get_harness_eval(eval_id)
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [eval_id]
        self._execute(
            f"UPDATE harness_evals SET {cols} WHERE id = ?",
            tuple(params),
        )
        return self.get_harness_eval(eval_id)

    def create_harness_eval_run(self, row: dict) -> dict:
        vp = row.get("verification_passed")
        vp_sql = None if vp is None else (1 if vp else 0)
        self._execute(
            """INSERT INTO harness_eval_runs (
                   id, eval_id, task_index, task_id, candidate_label,
                   model_ref, lora_name, session_id, capsule_id, status,
                   verification_passed, turns, tool_calls_total,
                   tool_calls_valid, wall_seconds, estimated_cost_usd,
                   error, started_at, finished_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["id"],
                row["eval_id"],
                int(row["task_index"]),
                row["task_id"],
                row["candidate_label"],
                row["model_ref"],
                row.get("lora_name"),
                row.get("session_id"),
                row.get("capsule_id"),
                row.get("status", "pending"),
                vp_sql,
                row.get("turns"),
                row.get("tool_calls_total"),
                row.get("tool_calls_valid"),
                row.get("wall_seconds"),
                row.get("estimated_cost_usd"),
                row.get("error"),
                row.get("started_at"),
                row.get("finished_at"),
            ),
        )
        return self.get_harness_eval_run(row["id"])

    def get_harness_eval_run(self, run_id: str) -> dict | None:
        row = self._execute(
            "SELECT * FROM harness_eval_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        return self._eval_run_row(row)

    def compares_models(self, session_id: str) -> bool:
        """Whether this session is one run of a model comparison."""
        return self._execute("SELECT 1 FROM harness_eval_runs WHERE session_id = ?",
                             (session_id,)).fetchone() is not None

    def list_harness_eval_runs(self, eval_id: str) -> list[dict]:
        rows = self._execute(
            """SELECT * FROM harness_eval_runs
                WHERE eval_id = ?
             ORDER BY task_index ASC, rowid ASC""",
            (eval_id,),
        ).fetchall()
        return [self._eval_run_row(r) for r in rows]

    def running_harness_evals(self) -> list[dict]:
        """Every comparison whose row says it is running, whether or not
        anything still runs it."""
        rows = self._execute(
            "SELECT * FROM harness_evals WHERE status = 'running'").fetchall()
        return [self._eval_row(r) for r in rows]

    def update_harness_eval_run(self, run_id: str, **fields) -> dict | None:
        allowed = {
            "session_id", "capsule_id", "status", "verification_passed",
            "check_output", "turns", "tool_calls_total", "tool_calls_valid", "wall_seconds",
            "estimated_cost_usd", "error", "started_at", "finished_at",
        }
        updates: dict = {}
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "verification_passed":
                updates[k] = None if v is None else (1 if v else 0)
            else:
                updates[k] = v
        if not updates:
            return self.get_harness_eval_run(run_id)
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [run_id]
        self._execute(
            f"UPDATE harness_eval_runs SET {cols} WHERE id = ?",
            tuple(params),
        )
        return self.get_harness_eval_run(run_id)
