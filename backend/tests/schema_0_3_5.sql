-- The tables of a database that Manifold 0.3.5 made (released 2026-12-29).
-- Never changed; tests/test_update_from_before.py reads it.
CREATE TABLE agent_capsules (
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
CREATE TABLE agent_contexts (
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
CREATE TABLE agent_runs (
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
    finished_at         TEXT
, created_by TEXT, require_approval INTEGER NOT NULL DEFAULT 0, approval_policy TEXT);
CREATE TABLE agent_steps (
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    at          TEXT NOT NULL,
    thought     TEXT,
    action      TEXT NOT NULL,
    args        TEXT NOT NULL,           -- JSON
    result      TEXT NOT NULL,           -- JSON observation fed back
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE api_principals (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    token_hash   TEXT NOT NULL UNIQUE,  -- sha256 hex of the token value
    created_at   TEXT NOT NULL,
    created_by   TEXT NOT NULL,          -- which principal minted this one
    last_used_at TEXT,
    revoked_at   TEXT
, role TEXT NOT NULL DEFAULT 'operator', max_hourly_spend_usd REAL);
CREATE TABLE approvals (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    action      TEXT NOT NULL,
    args        TEXT NOT NULL,          -- JSON
    status      TEXT NOT NULL,          -- pending|approved|denied|expired
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);
CREATE TABLE audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,
    actor       TEXT NOT NULL,      -- a principal name, or "backend"/"autopilot"
    action      TEXT NOT NULL,
    detail      TEXT
);
CREATE TABLE autowake_aliases (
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
CREATE TABLE cluster_nodes (
    cluster_id          TEXT NOT NULL,
    instance_id         TEXT NOT NULL,
    role                TEXT NOT NULL,   -- head|worker
    node_index          INTEGER NOT NULL,
    ip                  TEXT,
    -- The node's own status since Phase 118 (node_status_from_launch):
    -- booting|provisioning|active|failed|terminated. A row from before
    -- Phase 118 whose launch row is missing keeps what it was written with.
    status              TEXT NOT NULL,
    created_at          TEXT NOT NULL, hostname TEXT, mesh_ip TEXT, mesh_state TEXT, mesh_error TEXT, nccl_interface TEXT, status_detail TEXT,
    PRIMARY KEY (cluster_id, instance_id)
);
CREATE TABLE clusters (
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
, provider TEXT, created_by TEXT, connection_mode TEXT, mesh_mode TEXT, mesh_cidr TEXT, mesh_state TEXT, mesh_error TEXT, status_detail TEXT, teardown_requested_at TEXT, teardown_requested_by TEXT, mesh_port INTEGER, mesh_started_at TEXT, mesh_checked_at TEXT, mesh_report TEXT);
CREATE TABLE detached_commands (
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
    keeps_awake  INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE gateway_responses (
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
CREATE TABLE harness_checkpoints (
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
CREATE TABLE harness_command_allows (
    id          TEXT PRIMARY KEY,   -- "allow_" + 12 hex
    session_id  TEXT NOT NULL,
    command     TEXT NOT NULL,      -- compared exactly, never as a pattern
    cwd         TEXT NOT NULL,      -- the resolved folder the command runs in
    sandbox     TEXT NOT NULL,      -- host | docker | remote
    approval_id TEXT NOT NULL,      -- the card whose approval granted it
    granted_by  TEXT NOT NULL,      -- the principal who approved it
    granted_at  TEXT NOT NULL
);
CREATE TABLE harness_eval_runs (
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
CREATE TABLE harness_evals (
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
CREATE TABLE harness_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    at          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    data        TEXT NOT NULL             -- JSON object
);
CREATE TABLE harness_inbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    content     TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'user',   -- user | note
    created_by  TEXT,
    created_at  TEXT NOT NULL,
    consumed_at TEXT                            -- NULL = not taken yet
);
CREATE TABLE harness_sessions (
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
CREATE TABLE harness_subagents (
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
CREATE TABLE harness_tier_policies (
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
CREATE TABLE harness_turns (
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
CREATE TABLE instance_names (
    instance_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL
);
CREATE TABLE launches (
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
, max_lifetime_seconds REAL, max_active_seconds REAL, connected_at TEXT, created_by TEXT, purpose TEXT, extra_filesystems TEXT, bootstrap TEXT, create_unconfirmed_at TEXT, create_unconfirmed_name TEXT, ssh_unanswered_at TEXT);
CREATE TABLE notifications (
    id          TEXT PRIMARY KEY,
    at          TEXT NOT NULL,
    kind        TEXT NOT NULL,          -- see preferences.NOTIFICATION_KINDS
    title       TEXT NOT NULL,
    body        TEXT NOT NULL DEFAULT '',
    ref         TEXT,                   -- task/approval/run/instance id
    read        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE preferences (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL           -- JSON
);
CREATE TABLE project_brief (
    id                    INTEGER PRIMARY KEY CHECK (id = 1),
    content               TEXT NOT NULL DEFAULT '',
    updated_at            TEXT,
    updated_by            TEXT,
    updated_by_role       TEXT,
    writer_content_sha256 TEXT
);
CREATE TABLE proxy_requests (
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
CREATE TABLE registered_endpoints (
    instance_id  TEXT NOT NULL,
    port         INTEGER NOT NULL,
    model_id     TEXT NOT NULL,
    note         TEXT,
    created_by   TEXT,
    created_at   TEXT NOT NULL,
    PRIMARY KEY (instance_id, port)
);
CREATE TABLE research_keys (
    name         TEXT PRIMARY KEY,
    note         TEXT,
    created_by   TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT,
    last_used_at TEXT,
    last_used_by TEXT
);
CREATE TABLE run_capsule_result_summaries (
    capsule_id          TEXT PRIMARY KEY,
    recorded_at         TEXT NOT NULL,
    status              TEXT NOT NULL,
    runtime_seconds     REAL,            -- NULL = not known at settlement
    actual_cost_cents   INTEGER          -- NULL = not known at settlement
);
CREATE TABLE run_capsule_results (
    capsule_id          TEXT PRIMARY KEY,
    recorded_at         TEXT NOT NULL,
    status              TEXT NOT NULL,
    result_json         TEXT NOT NULL,
    result_sha256       TEXT NOT NULL
);
CREATE TABLE run_capsules (
    id                  TEXT PRIMARY KEY,
    task_id             TEXT NOT NULL UNIQUE,
    parent_capsule_id   TEXT,
    created_at          TEXT NOT NULL,
    template_name       TEXT NOT NULL,
    template_sha256     TEXT NOT NULL,
    snapshot_json       TEXT NOT NULL,
    capsule_sha256      TEXT NOT NULL
);
CREATE TABLE saved_copies (
    filesystem      TEXT PRIMARY KEY,
    size_bytes      INTEGER NOT NULL,
    measured_at     TEXT NOT NULL
);
CREATE TABLE scratch_caches (
    instance_id  TEXT NOT NULL,
    path         TEXT NOT NULL,     -- absolute, under /workspace/ephemeral/cache/
    task_id      TEXT NOT NULL,     -- the first task that declared it
    declared_at  TEXT NOT NULL,
    PRIMARY KEY (instance_id, path)
);
CREATE TABLE task_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id             TEXT NOT NULL,
    at                  TEXT NOT NULL,
    kind                TEXT NOT NULL,
    detail              TEXT,
    instance_id         TEXT,
    cost_cents_at_event INTEGER DEFAULT 0
);
CREATE TABLE task_logs (
    task_id     TEXT NOT NULL,
    seq         INTEGER NOT NULL,       -- ordering within a task
    at          TEXT NOT NULL,
    line        TEXT NOT NULL,
    box_line    INTEGER,                -- whole lines of the box's own log up to here
    PRIMARY KEY (task_id, seq)
);
CREATE TABLE tasks (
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
, target_instance_id TEXT, depends_on TEXT, created_by TEXT, storage_mode TEXT, provider TEXT, target_launch_id TEXT, group_id TEXT, group_rank INTEGER, group_role TEXT);
CREATE TABLE telemetry_samples (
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
CREATE TABLE volumes (
    name            TEXT PRIMARY KEY,
    zone            TEXT NOT NULL,
    size_gb         INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    formatted_at    TEXT,
    fstype          TEXT
);
CREATE TABLE watches (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    instance_type   TEXT NOT NULL,
    region          TEXT NOT NULL,
    filesystem      TEXT,               -- needed only for auto-launch
    auto_launch     INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,      -- watching|available|launching|launched|failed|cancelled|unanswerable
    last_checked    TEXT,
    triggered_at    TEXT,               -- when capacity was first seen; on a watch that goes on after a lost launch, when that was
    launch_id       TEXT,               -- its launch, while and after it runs
    detail          TEXT                -- why it was not launched, or goes on
, provider TEXT, created_by TEXT);
CREATE INDEX idx_agent_capsules_eval
    ON agent_capsules(eval_id);
CREATE INDEX idx_agent_capsules_session
    ON agent_capsules(session_id);
CREATE INDEX idx_agent_contexts_last_seen
    ON agent_contexts(last_seen_epoch);
CREATE INDEX idx_cluster_nodes_cluster_id
    ON cluster_nodes(cluster_id);
CREATE INDEX idx_detached_instance
    ON detached_commands(instance_id);
CREATE INDEX idx_gateway_responses_expires
    ON gateway_responses(expires_at);
CREATE INDEX idx_harness_ckpt_session
    ON harness_checkpoints(session_id, step_index);
CREATE UNIQUE INDEX idx_harness_command_allows_key
    ON harness_command_allows(session_id, command, cwd, sandbox);
CREATE INDEX idx_harness_eval_runs_eval
    ON harness_eval_runs(eval_id, task_index);
CREATE INDEX idx_harness_events_session
    ON harness_events(session_id, id);
CREATE INDEX idx_harness_inbox_session
    ON harness_inbox(session_id, consumed_at);
CREATE INDEX idx_harness_subagents_parent
    ON harness_subagents(parent_session_id);
CREATE INDEX idx_harness_subagents_root
    ON harness_subagents(root_session_id);
CREATE UNIQUE INDEX idx_harness_turns_step
    ON harness_turns(session_id, step_index);
CREATE INDEX idx_notifications_unread
    ON notifications(read, at);
CREATE INDEX idx_proxy_requests_created
    ON proxy_requests(created_at);
CREATE INDEX idx_run_capsules_created_at
    ON run_capsules(created_at DESC);
CREATE INDEX idx_task_events_task_id
    ON task_events(task_id);
CREATE INDEX idx_telemetry_instance
    ON telemetry_samples(instance_id);
CREATE INDEX idx_telemetry_instance_at
    ON telemetry_samples(instance_id, at);
