"""Fabricated launch history for mock mode, and ONLY for mock mode.

Mock mode (MANIFOLD_MOCK=1) has a working catalog, working launches and a
working dashboard, but it has no PAST: `db.create_launch` has exactly one
caller, the live launch path, so a freshly started demo backend shows a
spend page reading $0.00 over an empty ledger. Nothing to look at, nothing
to screenshot, nothing to check the cost arithmetic against.

This module fills that gap with fixture rows covering every cost state the
spend feature models, with the jobs that ran on some of those machines, a
model that is served on the one that still runs, and one agent session to
read. It writes invented dollar amounts into a ledger whose entire value is
being trustworthy, and there is no undo for that, so it is gated TWICE and
refuses unless BOTH gates agree:

  1. the caller passes `mock=True` explicitly, and
  2. the database THIS CONNECTION IS ATTACHED TO is named `<stem>-mock.db`.

One convention would be enough right up until the day it isn't. Two checks
you can read beat one you have to trust: gate 1 catches a caller who wired
the seeder into the wrong startup path, gate 2 catches a caller who wired
it into the right path but against the real database file.

Gate 2 asks SQLite (`PRAGMA database_list`) which file the connection it is
about to write through actually opened. It deliberately does not trust the
caller's `db_path` argument: a string that says `manifold-mock.db` next to a
connection open on `manifold.db` is precisely the wiring mistake this gate
exists to catch, and validating the string would wave it through. The
argument is still required, and must AGREE with the live file — a caller
that does not know where it is writing has no business writing here.

Everything it writes is identifiable by inspection:

  - launch ids are `seed-0001`, `seed-0002`, ... never a uuid, so `grep
    seed-` finds every fabricated row in the database, in a screenshot, or
    in a test assertion; the jobs are `seed-j01`, ..., and the session is
    `seed-session`; the first line of each says that it is invented,
    and so does the title of the session;
  - each row gets one `mock_seed` audit entry naming what was fabricated,
    so the Audit tab is a complete account of the invented spend.

Seeding is deterministic (fixed RNG seed) and idempotent (it no-ops if any
`seed-` row already exists). All spans are anchored to a `now_iso` passed
in by the caller, so the fixture is always "the last N days" and a chart
never grows a dead right edge as the fixture ages.

Two calls, not one: seed_mock_history() writes the ledger, and
register_live_instances() puts the instance behind its one still-running
launch into the mock cloud's listing. A demo that claims a box is running
must have a cloud that lists it, or the fixture is lying about the exact
number (live burn) it exists to show.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

from .hf_fixtures import FIXTURES
from .job_errors import what_the_log_says
from .lambda_api import DEFAULT_MOCK_TYPES, InstanceInfo
from .machine_names import gpu_of, short_gpu

# Every seeded launch id starts with this. Fixture data has to be findable
# by grep, not just by knowing which rows you put there.
SEED_ID_PREFIX = "seed-"

# Gate 2: the physically separate mock database (main.py derives this name
# from the real db path when MANIFOLD_MOCK=1).
MOCK_DB_SUFFIX = "-mock.db"

# The window the fixture can cover. One day is the smallest thing worth
# charting; a year matches the spend page's own history bound. Exported so
# the caller that reads MANIFOLD_MOCK_SEED_DAYS can clamp to the same range
# instead of keeping a second copy of it.
MIN_SEED_DAYS = 1
MAX_SEED_DAYS = 365

AUDIT_ACTOR = "backend"
AUDIT_ACTION = "mock_seed"

# The six-state cost model the spend feature reasons about; the fixture
# guarantees at least one launch in each of these five (the sixth, a launch
# still mid-flight, is what mock mode already produces on its own).
SEED_STATES = ("billed", "billing", "never_started", "unresolved",
               "rate_unknown")

# Fixed, so the same (days, now_iso) always draws the same picture.
_RNG_SEED = 76

# Namespace for the fake cloud instance ids, so those are deterministic too.
_INSTANCE_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "manifold:mock-seed")

# Prices and regions mirror the mock catalog in lambda_api.DEFAULT_MOCK_TYPES,
# so the fixture's arithmetic matches what a mock launch would really cost.
# Repeats are the weighting: cheap A10s are the common case, an 8x box is the
# occasional expensive day, which is what gives a per-day chart its shape.
_FILLER_MIX = (
    ("gpu_1x_a10", 129, "us-east-1"),
    ("gpu_1x_a10", 129, "us-west-2"),
    ("gpu_1x_a10", 129, "us-east-1"),
    ("gpu_1x_a100_sxm4", 199, "us-east-1"),
    ("gpu_1x_a100_sxm4", 199, "us-west-3"),
    ("gpu_1x_h100_sxm5", 429, "us-east-2"),
    ("gpu_1x_h100_sxm5", 429, "us-south-1"),
    ("gpu_8x_a100_80gb_sxm4", 2232, "us-midwest-1"),
)

# How many ordinary runs happen on a given day. The zero is deliberate: a
# chart with quiet days reads as real history, a flat line reads as a stub.
_RUNS_PER_DAY = (0, 1, 1, 2)

# The mock catalog ships exactly one filesystem, in us-east-1. Attaching it
# only to launches in that region keeps the fixture consistent with the
# region-match guard.
_MOCK_FILESYSTEM = "manifold-data"
_MOCK_FILESYSTEM_REGION = "us-east-1"

# The long fine-tune that dominates a month's bill. On one GPU: on eight it was
# $1,160 on one day, and next to that every other day of the chart was flat.
_LONG_RUN_HOURS = 52.0

# The address the fixture's running instance answers on. TEST-NET-1
# (RFC 5737), like the rest of mock mode, and a different host from the one
# a mock LAUNCH hands out so the two never share a host-key pin.
_MOCK_INSTANCE_IP = "192.0.2.20"


class SeedRefused(RuntimeError):
    """A safety gate said no. Nothing was written."""


@dataclass(frozen=True)
class _Job:
    """One fixture job on a fixture launch."""
    template: str
    parameters: dict
    begins: float                   # minutes after the machine was ready
    minutes: float | None           # None: until shortly before the machine ended
    outputs: tuple[str, ...]        # folders on the filesystem
    log: tuple[str, ...]
    exit_code: int = 0
    chained: bool = False           # waited for the job before it


@dataclass(frozen=True)
class _Row:
    """One fixture launch, decided in full before anything is written."""
    state: str                      # one of SEED_STATES
    requested_type: str
    launched_type: str | None       # None when it never launched
    region: str
    rate_cents: int                 # the catalog price for requested_type
    rate_known: bool                # False -> hourly_rate_cents ends up NULL
    status: str                     # active | failed | terminated
    attempts: int
    created_at: datetime
    launched_at: datetime | None    # None -> billing never started
    active_at: datetime | None
    terminated_at: datetime | None
    error: str | None
    with_instance: bool             # did a cloud instance id ever exist
    jobs: tuple[_Job, ...] = ()
    purpose: str | None = None
    failed_at: datetime | None = None


# -- writing --------------------------------------------------------------


def connected_db_path(db) -> str:
    """The database file `db` is ACTUALLY open on, according to SQLite.

    `PRAGMA database_list` returns one row per attached schema; 'main' is the
    file the connection was opened with, resolved by SQLite itself. That is
    the only answer that cannot be stale or mistaken, because it comes from
    the same connection the writes will go through.

    Returns '' for a connection with no file behind it (`:memory:`), which
    gate 2 then refuses like any other non-mock database.
    """
    return db.open_path()


def seed_mock_history(db, *, days: int, now_iso: str, mock: bool,
                      db_path: str) -> int:
    """Fabricate `days` of demo launch history. Returns the number of rows
    created (0 if history was already seeded).

    Refuses unless mock is True AND the database `db` is actually attached to
    is named '<stem>-mock.db' (and `db_path` names that same file).
    """
    # Gate 1. `is not True` rather than `not mock`: a safety gate should not
    # be satisfiable by a truthy accident such as the string "0".
    if mock is not True:
        raise SeedRefused(
            f"mock seed: refusing to fabricate launch history without an "
            f"explicit mock=True (got {mock!r}); this writes invented "
            f"dollar amounts into the spend ledger."
        )
    # Gate 2. Independent of gate 1 on purpose: the two fail for different
    # reasons, so one of them being wrong is not enough to lose real history.
    # Asked of the connection, not of the argument — see the module docstring.
    live_path = connected_db_path(db)
    if not Path(live_path).name.endswith(MOCK_DB_SUFFIX):
        raise SeedRefused(
            f"mock seed: refusing to fabricate launch history in "
            f"{live_path!r} (the database this connection is open on): only "
            f"a database named '<stem>{MOCK_DB_SUFFIX}' may hold fixture "
            f"spend."
        )
    if Path(db_path).resolve() != Path(live_path).resolve():
        raise SeedRefused(
            f"mock seed: refusing to fabricate launch history: the caller "
            f"passed db_path={db_path!r} but the connection is open on "
            f"{live_path!r}. A caller that does not know which database it "
            f"is writing to must not write invented spend into one."
        )
    if not MIN_SEED_DAYS <= days <= MAX_SEED_DAYS:
        raise ValueError(f"mock seed: days must be {MIN_SEED_DAYS}.."
                         f"{MAX_SEED_DAYS}, got {days!r}")

    now = _parse(now_iso)
    if has_seeded_history(db):
        # Idempotency, by no-op rather than clear-and-reseed: there is no
        # delete-launch API, and inventing one so a demo can re-roll its
        # numbers is not a trade worth making.
        return 0

    rows = sorted(_plan(days, now, Random(_RNG_SEED)),
                  key=lambda r: r.created_at)
    # The pages say "1x A10 (24 GB PCIe)" from the start, not once a form has asked.
    db.note_machine_types(
        "lambda", {t.name: t.description for t in DEFAULT_MOCK_TYPES.values()})
    ids: list[str] = []
    model_from = None
    for number, row in enumerate(rows, start=1):
        launch_id = f"{SEED_ID_PREFIX}{number:04d}"
        _write(db, launch_id, row)
        for job in row.jobs:
            after = ids[-1:] if job.chained else None
            ids.append(f"{SEED_ID_PREFIX}j{len(ids) + 1:02d}")
            _write_job(db, ids[-1], job, launch_id, row, after)
            if job is _MERGED:
                model_from = ids[-1]
        if row.status == "active":
            _queue_served_model(db, f"{SEED_ID_PREFIX}j{len(ids) + 1:02d}",
                                launch_id, [model_from])
    _write_session(db, now)
    return len(rows)


def has_seeded_history(db) -> bool:
    """Is there already fixture history in this database?"""
    return any(launch["id"].startswith(SEED_ID_PREFIX)
               for launch in db.list_launches())


def _write(db, launch_id: str, row: _Row) -> None:
    """Persist one fixture launch through db.py's own writers.

    The id and the creation time are passed to create_launch() as ordinary
    parameters, so db.py stays the only writer of the launches table and
    this module stays a plain caller of it.
    """
    db.create_launch(
        requested_type=row.requested_type,
        region=row.region,
        filesystem=_filesystem_for(row.region),
        connection_mode="direct-ssh",
        hourly_rate_cents=row.rate_cents,
        launch_id=launch_id,
        created_at=_iso(row.created_at),
        created_by=_CREATED_BY, purpose=row.purpose,
    )

    fields: dict = {"status": row.status, "attempts": row.attempts}
    if row.launched_type is not None:
        fields["launched_type"] = row.launched_type
    if row.launched_at is not None:
        fields["launched_at"] = _iso(row.launched_at)
    if row.active_at is not None:
        fields["active_at"] = _iso(row.active_at)
    if row.terminated_at is not None:
        fields["terminated_at"] = _iso(row.terminated_at)
    if row.error is not None:
        fields["error"] = row.error
    if row.failed_at is not None:
        # Otherwise it failed just now, and the page with the machines says so.
        fields["failed_at"] = _iso(row.failed_at)
    if row.with_instance:
        fields["lambda_instance_id"] = _instance_id(launch_id)
    if not row.rate_known:
        # The rate_unknown state: a run whose price was never recorded, so
        # the spend page has to say "unknown" instead of guessing.
        fields["hourly_rate_cents"] = None
    db.update_launch(launch_id, **fields)
    if row.with_instance:
        launch = db.get_launch(launch_id)
        kind = launch["launched_type"] or launch["requested_type"]
        db.name_machine(_instance_id(launch_id),
                        short_gpu(gpu_of(DEFAULT_MOCK_TYPES[kind]), kind))

    db.record_audit(AUDIT_ACTOR, AUDIT_ACTION, _audit_detail(launch_id, row))


def _write_job(db, task_id: str, job: _Job, launch_id: str, row: _Row,
               after: list[str] | None) -> None:
    """Persist one finished fixture job, on the machine of `launch_id`."""
    started = row.active_at + timedelta(minutes=job.begins)
    finished = (started + timedelta(minutes=job.minutes)
                if job.minutes is not None
                else row.terminated_at - timedelta(minutes=10))
    db.create_task(template=job.template, parameters=job.parameters,
                   task_id=task_id, depends_on=after, created_by=_CREATED_BY,
                   created_at=_iso(started - timedelta(seconds=20)))
    db.update_task(
        task_id, status="failed" if job.exit_code else "succeeded",
        instance_id=_instance_id(launch_id), started_at=_iso(started),
        finished_at=_iso(finished), exit_code=job.exit_code,
        error=(f"container exited {job.exit_code}"
               + what_the_log_says(job.log, job.exit_code, job.template)
               if job.exit_code else ""),
        output_paths=[f"/lambda/nfs/{_MOCK_FILESYSTEM}/{folder}"
                      for folder in job.outputs])
    for line in ("[demo] This job is invented: nothing ran.", *job.log):
        db.append_task_log(task_id, line, at=_iso(finished))
    db.record_audit(AUDIT_ACTOR, AUDIT_ACTION,
                    f"{task_id}: fabricated {job.template} job on {launch_id}; "
                    f"mock-mode demo data, not real spend")


def _queue_served_model(db, task_id: str, launch_id: str,
                        after: list[str]) -> None:
    """The model from the invented jobs, served on the machine that runs.

    Only queued here. The dispatcher starts it like any other job, so what the
    pages say about it (ready, chat, a session with it) is what the mock cloud
    really does. Not on the usual port: that stays free for the first server
    that a visitor starts."""
    db.create_task(template="vllm-serve", task_id=task_id, parameters={
        "model_id": f"/data/models/{_MODEL}", "served_model_name": _MODEL,
        "port": 8081, "extra_args": "--max-num-seqs 8"},
        target_instance_id=_instance_id(launch_id), depends_on=after,
        created_by=_CREATED_BY)
    db.record_audit(AUDIT_ACTOR, AUDIT_ACTION,
                    f"{task_id}: queued a server for the invented model "
                    f"{_MODEL} on {launch_id}; mock-mode demo data, not real "
                    f"spend")


def register_live_instances(db, client) -> list[str]:
    """Tell a MockLambdaClient about the fixture launches that claim to be
    running, so the mock cloud really lists what the ledger says is billing.
    Returns the instance ids registered.

    Both halves of the fixture have to agree. A launch row only reaches
    'active' AFTER its instance id is stored, so a running row whose
    instance the cloud does not list is a shape real data cannot produce —
    and the reconcile sweep would rightly close it seconds into the demo,
    leaving the spend page reporting no live burn at all. Registering the
    instance here fixes that at the source instead of teaching the cost
    model or the sweep to make an exception for fixture rows.

    A consequence, and the honest one: that instance is running as far as
    every guard is concerned, so it counts toward the concurrency limit and
    the hourly budget exactly as a real box would.
    """
    registered: list[str] = []
    for launch in db.list_launches():
        instance_id = launch["lambda_instance_id"]
        if not launch["id"].startswith(SEED_ID_PREFIX) or not instance_id:
            continue
        if launch["status"] != "active":
            continue
        type_name = launch["launched_type"] or launch["requested_type"]
        type_info = DEFAULT_MOCK_TYPES[type_name]
        client.instances[instance_id] = InstanceInfo(
            id=instance_id,
            # What the launch path names an instance: manifold-<launch id>.
            name=f"manifold-{launch['id']}",
            status="active",
            ip=_MOCK_INSTANCE_IP,
            region=launch["region"],
            instance_type=type_name,
            hourly_rate_cents=type_info.price_cents_per_hour,
            gpu_description=type_info.gpu_description,
            file_system_names=([launch["filesystem"]]
                               if launch["filesystem"] else []),
        )
        registered.append(instance_id)
    return registered


def _write_session(db, now: datetime) -> None:
    """One finished agent session, to read on the Workbench.

    The demo refuses a real one in a folder of this computer, and it should: it
    has no API token, so nothing would guard the commands. This shows what such
    a session looks like. The rows have the shape of a recorded real one."""
    session = f"{SEED_ID_PREFIX}session"
    clock = now - timedelta(hours=20)
    begun, prompt = _iso(clock), "Invented for the demo: no model has read this."
    turns = [("user", {"content": _TASK})]
    used, steps = 0, 0
    for tokens, cached, written, seconds, call, result in _STEPS:
        used, steps = used + tokens + written, steps + 1
        reply = {"latency_ms": int(seconds * 1000), "cached_tokens": cached,
                 "usage": {"prompt_tokens": tokens, "completion_tokens": written,
                           "total_tokens": tokens + written,
                           "prompt_tokens_details": {"cached_tokens": cached}}}
        if call is None:
            turns.append(("assistant", {**reply, "content": result}))
            continue
        name, arguments, meta = call
        call_id = f"call_{steps}"
        turns.append(("assistant", {**reply, "tool_calls": [
            {"id": call_id, "name": name, "arguments": json.dumps(arguments)}]}))
        turns.append(("tool", {"content": result, "tool_name": name,
                               "tool_call_id": call_id,
                               "meta": {"ok": True, **meta}}))
    for role, turn in turns:
        clock += timedelta(milliseconds=turn.get("latency_ms", 0))
        db.add_harness_turn(session, role, at=_iso(clock), **turn)
    db.create_harness_session({
        "id": session, "title": "Invented example: fix the discount",
        "created_by": _CREATED_BY, "workspace_kind": "local",
        "workspace_root": "/home/demo/shop", "sandbox": "host",
        "model_ref": "Qwen/Qwen3-8B", "status": "completed",
        "system_prompt": prompt, "tools_json": "[]",
        "system_prompt_hash": hashlib.sha256(f"{prompt}\n[]".encode()).hexdigest(),
        "tool_mode": "native", "context_window": 32768,
        "context_window_source": "server", "max_output_tokens": 4096,
        "gated_classes": ["gpu_spend", "shell_mutating", "shell_destructive",
                          "external_mcp_write"],
        "mcp_servers": [], "tokens_used": used,
        "last_prompt_tokens": _STEPS[-1][0], "last_call_epoch": 0,
        "steps_this_run": steps, "run_seq": 1,
        "created_at": begun, "updated_at": _iso(clock)})
    for step, changed in ((5, []), (7, [{"status": "M", "path": "prices.py"}])):
        db.add_harness_checkpoint({
            "id": f"{SEED_ID_PREFIX}checkpoint-{step}", "session_id": session,
            "step_index": step, "kind": "auto", "files_changed": changed,
            "git_ref": f"refs/manifold/checkpoints/{session}/{step}",
            "commit_sha": hashlib.sha1(f"{session}/{step}".encode()).hexdigest(),
            "created_at": begun})
    db.record_audit(AUDIT_ACTOR, AUDIT_ACTION,
                    f"{session}: fabricated agent session; mock-mode demo data, "
                    f"not real spend")


def add_files(storage, now_iso: str) -> None:
    """What the invented jobs read and wrote, on the mock filesystem. The
    dates are those of the jobs, roughly."""
    now = _parse(now_iso)
    # Its config is really there, because a plan for the model reads it (Phase 630).
    config = f"models/{_MODEL}/config.json"
    storage.put(config, json.dumps(FIXTURES[_BASE_MODEL]["config"], indent=2).encode())
    # And so are the texts that a visitor can open (Phase 663).
    for name, text in _TEXTS.items():
        storage.put(name, text.encode())
    for name, size, hours_ago in (
            *((name, storage.files.get(name) if name in _TEXTS else size, ago)
              for name, size, ago in _FILES), (config, storage.files[config], 67.7)):
        storage.files[name] = size
        storage.modified[name] = _iso(now - timedelta(hours=hours_ago))


# -- the fixture ----------------------------------------------------------

# Whose machines and jobs these are: nobody's, and the pages say so.
_CREATED_BY = "demo"

# The model that the invented jobs make: trained, merged, and served now.
_MODEL = "support-8b"
_BASE_MODEL = "Qwen/Qwen3-8B"

# The A10 had too little memory for the training, an A100 did it, and then the
# adapter was merged.
_TRAINING = {"config_path": f"{_MODEL}.yaml", "output_dir": f"{_MODEL}-lora"}
_TOO_SMALL = _Job(
    "axolotl-finetune", _TRAINING, begins=3, minutes=6.5,
    outputs=("outputs", "cache/huggingface"), exit_code=1, log=(
        "Loading Qwen/Qwen3-8B",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.95 GiB."))
_TRAINED = _Job(
    "axolotl-finetune", _TRAINING, begins=5, minutes=112,
    outputs=("outputs", "cache/huggingface"), log=(
        "Loading Qwen/Qwen3-8B",
        "{'loss': 1.412, 'epoch': 0.5}",
        "{'loss': 0.973, 'epoch': 1.0}",
        "{'loss': 0.861, 'epoch': 2.0}",
        f"Model saved to /data/output/{_MODEL}-lora"))
_MERGED = _Job(
    "lora-merge", {"adapter_dir": f"{_MODEL}-lora", "output_name": _MODEL},
    begins=121, minutes=9, outputs=("models", "cache/huggingface"),
    chained=True, log=(
        "manifold: merging adapter into base weights...",
        f"manifold: merged model written to /data/models/{_MODEL}"))
_LONG = _Job(
    "axolotl-finetune",
    {"config_path": "contracts-14b.yaml", "output_dir": "contracts-lora"},
    begins=12, minutes=None, outputs=("outputs", "cache/huggingface"), log=(
        "Loading Qwen/Qwen3-14B",
        "{'loss': 0.644, 'epoch': 3.0}",
        "Model saved to /data/output/contracts-lora"))
_TRANSCRIBED = _Job(
    "whisper-batch", {"input_dir": "datasets/interviews"}, begins=8, minutes=47,
    outputs=("transcripts", "cache/huggingface"), log=(
        "loading faster-whisper 'large-v3' on CUDA (float16) ...",
        "done: 1 transcribed, 0 failed -> /data/output"))

# What the agent of the invented session was asked, and its five replies: tokens
# read (and how many of them from the cache), tokens written, seconds, the call
# with what the harness notes beside its result, and the result.
_TASK = ("[demo] This session is invented: nothing ran.\n\nThe discount in "
         "prices.py is wrong. Find out why, fix it and run the test.")
_WRONG, _RIGHT = "return price - percent", "return max(0, price - price * percent / 100)"
_STEPS = (
    (3196, 0, 31, 1.9, ("read_file", {"path": "prices.py"}, {}),
     "     1\tdef with_discount(price, percent):\n"
     '     2\t    """The price after a discount, never below zero."""\n'
     f"     3\t    {_WRONG}"),
    (3326, 3216, 33, 0.8, ("read_file", {"path": "test_prices.py"}, {}),
     "     1\tfrom prices import with_discount\n     2\t\n"
     '     3\tassert with_discount(80, 25) == 60\n     4\tprint("1 passed")'),
    (3451, 3344, 78, 1.8,
     ("edit_file", {"path": "prices.py", "old_text": _WRONG, "new_text": _RIGHT},
      {"data": {"path": "prices.py", "replacements": 1, "lines": [3]}}),
     "Edited prices.py: replaced 1 occurrence (line 3).\n"
     "--- a/prices.py\n+++ b/prices.py\n@@ -1,3 +1,3 @@\n"
     " def with_discount(price, percent):\n"
     '     """The price after a discount, never below zero."""\n'
     f"-    {_WRONG}\n+    {_RIGHT}"),
    (3642, 3520, 34, 0.9,
     ("run_shell", {"command": "python3 test_prices.py"},
      {"approval": "approved", "approval_class": "shell_mutating",
       "risk": "mutating", "data": {"exit_code": 0, "sandbox": "host",
                                    "risk": "mutating", "cwd": "."}}),
     "exit 0\n1 passed"),
    (3752, 3664, 29, 0.7, None,
     "It took the percentage off as an amount: 25 % of 80 is 20, not 25. "
     "The test passes now."),
)

# On the mock filesystem: name, bytes, hours ago.
_CONFIG = """\
# The config of an invented training.
base_model: {model}
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true
datasets:
  - path: /data/synthesized/{data}.jsonl
    type: chat_template
dataset_prepared_path: /tmp/axolotl/prepared
val_set_size: 0.05
sequence_len: 4096
micro_batch_size: 4
gradient_accumulation_steps: 4
num_epochs: 3
learning_rate: 0.0002
optimizer: adamw_torch
lr_scheduler: cosine
gradient_checkpointing: true
output_dir: /data/output/{out}
"""
_TEXTS = {
    f"configs/{_MODEL}.yaml": _CONFIG.format(
        model=_BASE_MODEL, data=_MODEL, out=f"{_MODEL}-lora"),
    "configs/contracts-14b.yaml": _CONFIG.format(
        model="Qwen/Qwen3-14B", data="contracts", out="contracts-lora"),
    "transcripts/day1.srt": """\
1
00:00:00,000 --> 00:00:04,200
This transcript is invented: nobody said it.

2
00:00:04,200 --> 00:00:09,800
A real one has the words of your recording, with their times.
""",
}

_FILES = (
    (f"configs/{_MODEL}.yaml", 1_204, 191),
    (f"synthesized/{_MODEL}.jsonl", 18_734_112, 192),
    (f"outputs/{_MODEL}-lora/adapter_model.safetensors", 174_655_536, 68),
    (f"models/{_MODEL}/model.safetensors", 16_381_517_208, 67.7),
    ("configs/contracts-14b.yaml", 1_377, 59),
    ("outputs/contracts-lora/adapter_model.safetensors", 256_939_432, 6.2),
    ("transcripts/day1.srt", 48_211, 2.4),
)


def _plan(days: int, now: datetime, rng: Random) -> list[_Row]:
    """Decide every fixture row, relative to `now`. Pure: no writes."""
    window_hours = days * 24.0

    def ago(hours: float) -> datetime:
        """A moment `hours` before now, never earlier than the window."""
        return now - timedelta(hours=min(hours, window_hours))

    rows: list[_Row] = []

    # billing: the box that is running right now, cost still accruing. The mock
    # machines say that they have an A10, and most job templates need the
    # filesystem, which is in this region: the first job of a visitor runs.
    launched = ago(3.4)
    rows.append(_Row(
        state="billing",
        requested_type="gpu_1x_a10", launched_type="gpu_1x_a10",
        region=_MOCK_FILESYSTEM_REGION, rate_cents=129, rate_known=True,
        status="active", attempts=1,
        created_at=launched - timedelta(seconds=40),
        launched_at=launched,
        active_at=launched + timedelta(minutes=4),
        terminated_at=None, error=None,
        # It carries a cloud instance id, like every real 'active' launch
        # does (a launch only reaches 'active' after its id is stored).
        # register_live_instances() then puts that instance into the mock
        # cloud's listing, so the row is genuinely running rather than
        # merely claiming to be: the sweep leaves it alone, and the spend
        # page shows real live burn.
        with_instance=True, jobs=(_TRANSCRIBED,), purpose=f"serves {_MODEL}",
    ))

    # never_started: capacity ran out, no instance ever existed, so the cost
    # is a known zero rather than an unknown.
    asked = ago(40.0)
    rows.append(_Row(
        state="never_started",
        requested_type="gpu_8x_h100_sxm5", launched_type=None,
        region="us-south-1", rate_cents=3192, rate_known=True,
        status="failed", attempts=5,
        created_at=asked, launched_at=None, active_at=None,
        terminated_at=None, failed_at=asked + timedelta(minutes=4),
        error="no capacity for gpu_8x_h100_sxm5 in us-south-1 after 5 "
              "attempts",
        with_instance=False,
    ))

    # unresolved: it launched, so it billed, but it never reached 'active'
    # and nothing ever wrote a terminated_at. The cost has a floor and no
    # ceiling, which is exactly the case a spend page must not silently
    # round to zero.
    launched = ago(110.0)
    rows.append(_Row(
        state="unresolved",
        requested_type="gpu_1x_a100_sxm4", launched_type="gpu_1x_a100_sxm4",
        region="us-west-3", rate_cents=199, rate_known=True,
        status="failed", attempts=1,
        created_at=launched - timedelta(seconds=25),
        launched_at=launched, active_at=None, terminated_at=None,
        failed_at=launched + timedelta(minutes=40),
        error="the machine did not become active within 40 min; it may still be "
              "running and cost money: terminate it if you do not want it.",
        with_instance=True,
    ))

    # rate_unknown: a finished run whose hourly price was never recorded.
    launched = ago(190.0)
    rows.append(_Row(
        state="rate_unknown",
        requested_type="gpu_1x_a10", launched_type="gpu_1x_a10",
        region="us-east-1", rate_cents=129, rate_known=False,
        status="terminated", attempts=1,
        created_at=launched - timedelta(seconds=30),
        launched_at=launched,
        active_at=launched + timedelta(minutes=3),
        terminated_at=launched + timedelta(hours=3.5),
        error=None, with_instance=True, jobs=(_TOO_SMALL,),
    ))

    # billed, multi-day: the long fine-tune. Clamped so it still fits when
    # the demo window is short.
    long_hours = min(_LONG_RUN_HOURS, max(2.0, window_hours - 8.0))
    ended = ago(6.0)
    launched = ended - timedelta(hours=long_hours)
    rows.append(_Row(
        state="billed",
        requested_type="gpu_1x_a100_sxm4", launched_type="gpu_1x_a100_sxm4",
        region="us-east-1", rate_cents=199, rate_known=True,
        status="terminated", attempts=1,
        created_at=launched - timedelta(seconds=55),
        launched_at=launched,
        active_at=launched + timedelta(minutes=6),
        terminated_at=ended, error=None, with_instance=True, jobs=(_LONG,),
    ))

    # billed, after a fallback: asked for an H100, got an A100 after two
    # capacity retries, and is billed at the price of what actually ran.
    launched = ago(70.0)
    rows.append(_Row(
        state="billed",
        requested_type="gpu_1x_h100_sxm5", launched_type="gpu_1x_a100_sxm4",
        region="us-east-1", rate_cents=199, rate_known=True,
        status="terminated", attempts=3,
        created_at=launched - timedelta(minutes=2),
        launched_at=launched,
        active_at=launched + timedelta(minutes=4),
        terminated_at=launched + timedelta(hours=2.75),
        error=None, with_instance=True, jobs=(_TRAINED, _MERGED),
    ))

    # billed, filler: ordinary finished runs spread over the window.
    for day in range(1, days):
        for _ in range(rng.choice(_RUNS_PER_DAY)):
            start_hours_ago = day * 24 - rng.randrange(0, 20)
            requested, rate, region = rng.choice(_FILLER_MIX)
            # Never let a finished run spill past `now`.
            hours = min(round(rng.uniform(0.3, 5.5), 2),
                        max(0.25, start_hours_ago - 1.0))
            launched = ago(start_hours_ago)
            rows.append(_Row(
                state="billed",
                requested_type=requested, launched_type=requested,
                region=region, rate_cents=rate, rate_known=True,
                status="terminated", attempts=1,
                created_at=launched - timedelta(seconds=35),
                launched_at=launched,
                active_at=launched + timedelta(minutes=4),
                terminated_at=launched + timedelta(hours=hours),
                error=None, with_instance=True,
            ))

    return rows


# -- helpers --------------------------------------------------------------


def _parse(now_iso: str) -> datetime:
    """The anchor every fixture span is measured back from."""
    try:
        moment = datetime.fromisoformat(now_iso)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"mock seed: now_iso is not an ISO timestamp: {now_iso!r}"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    """Same shape db.utcnow() writes, so fixture and live rows compare."""
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _filesystem_for(region: str) -> str | None:
    return _MOCK_FILESYSTEM if region == _MOCK_FILESYSTEM_REGION else None


def _instance_id(launch_id: str) -> str:
    """A deterministic stand-in for Lambda's 32-hex instance id, still
    obviously fixture data at a glance."""
    return "seed" + uuid.uuid5(_INSTANCE_NAMESPACE, launch_id).hex[4:]


def _audit_detail(launch_id: str, row: _Row) -> str:
    """The Audit tab's account of one fabricated launch."""
    rate = ("an unknown rate" if not row.rate_known
            else f"${row.rate_cents / 100:.2f}/hr")
    if row.launched_at is None:
        span = "never launched, so never billed"
    elif row.terminated_at is not None:
        span = f"ran {_iso(row.launched_at)} to {_iso(row.terminated_at)}"
    elif row.status == "active":
        span = f"still running since {_iso(row.launched_at)}"
    else:
        span = f"launched {_iso(row.launched_at)}, never closed out"
    return (f"{launch_id}: fabricated {row.state} launch, "
            f"{row.requested_type} in {row.region} at {rate}, {span}; "
            f"mock-mode demo data, not real spend")
