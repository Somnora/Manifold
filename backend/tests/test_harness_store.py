"""Phase 119: the agent harness's storage (db.py harness_* methods) and its
domain layer (app/harness/persistence.py).

Everything runs on a temp SQLite file: no network, no model, no git.
"""

from __future__ import annotations

import json
import sqlite3
import threading

import pytest

from app.db import SCHEMA, Database
from app.harness.persistence import (
    RESTART_CAUSE,
    TEXT_INTERRUPTED_STOP_UNKNOWN,
    TEXT_INTERRUPTED_STOPPED,
    TEXT_RESTARTED_WHILE_RUNNING,
    TOOL_EVENT_STEP_KEY,
    USER_INTERRUPT_CAUSE,
    HarnessStore,
    SessionNotFound,
    coherent_fork_step,
    new_session_id,
    system_prompt_hash,
)

HARNESS_TABLES = {"harness_sessions", "harness_turns", "harness_checkpoints",
                  "harness_events", "harness_inbox"}
HARNESS_INDEXES = {"idx_harness_turns_step", "idx_harness_ckpt_session",
                   "idx_harness_events_session", "idx_harness_inbox_session"}

SYSTEM_PROMPT = "You are Manifold's coding agent.\n## Repository instructions\n..."
TOOLS_JSON = '[{"function":{"name":"read_file"},"type":"function"}]'


def session_row(**overrides) -> dict:
    row = dict(
        id=new_session_id(), title="Fix the failing tests", created_by="alice",
        workspace_kind="none", workspace_root=None, instance_id=None,
        sandbox="none", model_ref="qwen3-coder", status="idle",
        system_prompt=SYSTEM_PROMPT, tools_json=TOOLS_JSON,
        system_prompt_hash=system_prompt_hash(SYSTEM_PROMPT, TOOLS_JSON),
        tool_mode="native", tool_mode_reason="assumed: OpenAI-compatible engine",
        context_window=32768, context_window_source="server",
        max_output_tokens=16384, temperature=0.2,
        gated_classes=["gpu_spend", "shell_mutating"], mcp_servers=["docs"],
    )
    row.update(overrides)
    return row


def make_session(db: Database, **overrides) -> dict:
    row = session_row(**overrides)
    db.create_harness_session(row)
    return db.get_harness_session(row["id"])


def schema_names(db: Database) -> set[str]:
    return {r["name"] for r in db._execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")}


def call(call_id: str, name: str = "read_file", arguments: str = "{}") -> dict:
    return {"id": call_id, "name": name, "arguments": arguments}


@pytest.fixture
def store(db) -> HarnessStore:
    return HarnessStore(db)


# -- tables and migrations -----------------------------------------------------


def test_tables_exist_and_reopening_the_same_file_is_idempotent(tmp_path):
    path = str(tmp_path / "manifold.db")
    first = Database(path)
    session = make_session(first)
    first.add_harness_turn(session["id"], "user", content="hello")
    first.close()

    for _ in range(2):
        again = Database(path)
        try:
            assert HARNESS_TABLES | HARNESS_INDEXES <= schema_names(again)
            assert again.get_harness_session(session["id"]) == session
            turns = again.list_harness_turns(session["id"])
            assert [(t["step_index"], t["content"]) for t in turns] == [(0, "hello")]
        finally:
            again.close()


def test_a_database_from_before_the_phase_gains_the_harness_tables(tmp_path):
    """Build the pre-phase-119 schema with raw sqlite3 (today's SCHEMA minus
    the harness tables, which is all this phase adds), put an Autopilot
    approval in it, and open it with Database."""
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    for table in HARNESS_TABLES:
        conn.execute(f"DROP TABLE {table}")     # drops its indexes too
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert not (HARNESS_TABLES | HARNESS_INDEXES) & names
    conn.execute(
        "INSERT INTO agent_runs (id, created_at, goal, brain_instance_id, "
        "status, max_steps) VALUES ('run1', '2026-12-01T00:00:00+00:00', "
        "'Launch a GPU.', 'i-1', 'running', 10)")
    conn.execute(
        "INSERT INTO approvals (id, run_id, seq, action, args, status, "
        "created_at) VALUES ('ap1', 'run1', 1, 'launch_gpu', '{}', "
        "'pending', '2026-12-01T00:00:01+00:00')")
    conn.commit()
    conn.close()

    db = Database(path)
    try:
        assert HARNESS_TABLES | HARNESS_INDEXES <= schema_names(db)
        columns = {r[1] for r in db._execute("PRAGMA table_info(harness_sessions)")}
        assert {"last_call_epoch", "run_seq", "last_prompt_tokens",
                "prefix_epoch"} <= columns
        [approval] = db.pending_approvals()
        assert approval["run_goal"] == "Launch a GPU."
        session = make_session(db)
        assert session["run_seq"] == 0 and session["last_call_epoch"] is None
    finally:
        db.close()


# -- sessions ------------------------------------------------------------------


def test_a_session_reads_back_decoded_and_unknowns_stay_none(db):
    session = make_session(db, token_budget=None, spend_limit_usd=None)
    assert session["gated_classes"] == ["gpu_spend", "shell_mutating"]
    assert session["mcp_servers"] == ["docs"]
    assert session["manifold_ops"] is True
    assert session["tokens_estimated"] is False
    assert session["tools_json"] == TOOLS_JSON           # never re-encoded
    assert session["system_prompt"] == SYSTEM_PROMPT
    assert session["prefix_epoch"] == 0 and session["run_seq"] == 0
    assert session["tokens_used"] == 0
    # Unknown or unset stays None: never 0, never False.
    for key in ("last_prompt_tokens", "last_call_epoch", "token_budget",
                "spend_limit_usd", "last_error", "status_reason",
                "parent_session_id", "forked_from_step"):
        assert session[key] is None, key
    assert "gated_classes_json" not in session and "mcp_servers_json" not in session
    assert db.get_harness_session("hs_missing") is None


def test_create_refuses_unknown_missing_and_invalid_fields(db):
    with pytest.raises(ValueError, match="unknown harness session field"):
        db.create_harness_session(session_row(gated_classes_json="[]"))
    with pytest.raises(ValueError, match="missing"):
        db.create_harness_session(session_row(system_prompt=None))
    with pytest.raises(ValueError, match="unknown harness status"):
        db.create_harness_session(session_row(status="sleeping"))


def test_update_is_allowlisted_and_always_stamps_updated_at(db):
    old = "2026-01-01T00:00:00+00:00"
    session = make_session(db, created_at=old, updated_at=old)
    db.update_harness_session(session["id"], tokens_used=1200,
                              tokens_estimated=True, last_prompt_tokens=900,
                              last_call_epoch=0, last_error="boom")
    after = db.get_harness_session(session["id"])
    assert after["tokens_used"] == 1200 and after["tokens_estimated"] is True
    assert after["last_prompt_tokens"] == 900 and after["last_call_epoch"] == 0
    assert after["updated_at"] != old and after["created_at"] == old
    # status and run_seq only move through the compare-and-set methods.
    for field in ("status", "status_reason", "run_seq", "workspace_root",
                  "updated_at", "nonsense"):
        with pytest.raises(ValueError):
            db.update_harness_session(session["id"], **{field: "x"})


def test_sessions_list_newest_first_and_filter_by_status(db):
    a = make_session(db, created_at="2026-12-01T00:00:00+00:00")
    b = make_session(db, created_at="2026-12-02T00:00:00+00:00", status="running")
    c = make_session(db, created_at="2026-12-02T00:00:00+00:00", status="paused")
    assert [s["id"] for s in db.list_harness_sessions()] == [c["id"], b["id"], a["id"]]
    assert [s["id"] for s in db.list_harness_sessions(limit=1)] == [c["id"]]
    running = db.list_harness_sessions(limit=None, statuses=("running", "waiting_approval"))
    assert [s["id"] for s in running] == [b["id"]]
    with pytest.raises(ValueError):
        db.list_harness_sessions(statuses=("bogus",))


def test_set_status_is_a_compare_and_set(db):
    session = make_session(db, status="running")
    sid = session["id"]
    assert db.set_harness_status(sid, "paused", "budget", only_if=("idle",)) is False
    assert db.get_harness_session(sid)["status"] == "running"
    assert db.set_harness_status(sid, "paused", "token_budget_reached",
                                 only_if=("running", "waiting_approval")) is True
    after = db.get_harness_session(sid)
    assert (after["status"], after["status_reason"]) == ("paused", "token_budget_reached")
    # The run guard: a write naming another run changes nothing.
    assert db.set_harness_status(sid, "failed", "x", run_seq=7) is False
    assert db.set_harness_status("hs_missing", "paused") is False
    with pytest.raises(ValueError):
        db.set_harness_status(sid, "asleep")
    with pytest.raises(ValueError):
        db.set_harness_status(sid, "paused", only_if=())


def test_a_run_starts_once_and_each_start_gets_a_new_run_seq(db):
    session = make_session(db, status="paused", status_reason="interrupted_by_user")
    sid = session["id"]
    db.update_harness_session(sid, steps_this_run=9)
    at_rest = ("idle", "completed", "paused", "failed")

    assert db.start_harness_run(sid, at_rest) == 1
    started = db.get_harness_session(sid)
    assert started["status"] == "running"
    assert started["status_reason"] is None        # the pause reason is cleared
    assert started["steps_this_run"] == 0
    assert db.start_harness_run(sid, at_rest) is None   # already running

    db.set_harness_status(sid, "completed", only_if=("running",))
    assert db.start_harness_run(sid, at_rest) == 2
    assert db.start_harness_run("hs_missing", at_rest) is None
    with pytest.raises(ValueError):
        db.start_harness_run(sid, ("running",))


def test_the_run_safety_net_only_fails_its_own_run(db):
    sid = make_session(db)["id"]
    first = db.start_harness_run(sid, ("idle",))
    db.set_harness_status(sid, "paused", "interrupted_by_user")
    second = db.start_harness_run(sid, ("paused",))
    assert second == first + 1

    # The first run's finally block runs late: it must not touch run two.
    assert db.fail_harness_run_if_current(sid, first, "internal error: KeyError") is False
    assert db.get_harness_session(sid)["status"] == "running"

    assert db.fail_harness_run_if_current(sid, second, "internal error: KeyError") is True
    failed = db.get_harness_session(sid)
    assert failed["status"] == "failed"
    assert failed["status_reason"] == failed["last_error"] == "internal error: KeyError"
    # A run that already wrote a terminal status is left alone.
    third = db.start_harness_run(sid, ("failed",))
    db.set_harness_status(sid, "completed", run_seq=third)
    assert db.fail_harness_run_if_current(sid, third, "late") is False
    assert db.get_harness_session(sid)["status"] == "completed"


# -- turns ---------------------------------------------------------------------


def test_step_allocation_is_atomic_under_concurrent_threads(db):
    sid = make_session(db)["id"]
    other = make_session(db)["id"]
    threads, per_thread = 8, 25
    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []

    def writer(n: int) -> None:
        try:
            barrier.wait()
            for i in range(per_thread):
                db.add_harness_turn(sid, "user", content=f"{n}-{i}")
                if i % 5 == 0:
                    db.add_harness_turn(other, "user", content="noise")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    workers = [threading.Thread(target=writer, args=(n,)) for n in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert errors == []
    steps = [t["step_index"] for t in db.list_harness_turns(sid)]
    assert steps == list(range(threads * per_thread))
    other_steps = [t["step_index"] for t in db.list_harness_turns(other)]
    assert other_steps == list(range(len(other_steps)))


def test_turns_decode_and_filter_by_step(db):
    sid = make_session(db)["id"]
    user = db.add_harness_turn(sid, "user", content="run the tests")
    assistant = db.add_harness_turn(
        sid, "assistant", content="", reasoning_content="think",
        tool_calls=[call("c1", "run_shell", '{"command":"pytest"}')],
        usage={"prompt_tokens": 900, "completion_tokens": 40},
        latency_ms=812, cached_tokens=640)
    final = db.add_harness_turn(sid, "assistant", content="done", tool_calls=[])

    assert user["step_index"] == 0 and user["meta"] == {}
    assert user["usage"] is None and user["tool_calls"] is None   # not reported / none
    assert assistant["tool_calls"] == [call("c1", "run_shell", '{"command":"pytest"}')]
    assert assistant["usage"]["prompt_tokens"] == 900
    assert assistant["cached_tokens"] == 640 and assistant["latency_ms"] == 812
    assert final["tool_calls"] is None             # [] and None are one fact
    assert "tool_calls_json" not in final and "meta_json" not in final
    assert [t["step_index"] for t in db.list_harness_turns(sid, after_step=0)] == [1, 2]
    assert [t["step_index"] for t in db.list_harness_turns(sid, through_step=1)] == [0, 1]
    with pytest.raises(ValueError):
        db.add_harness_turn(sid, "system", content="x")


def test_turn_meta_merges_and_unknown_turns_raise(db):
    sid = make_session(db)["id"]
    turn = db.add_harness_turn(sid, "tool", content="ok", tool_call_id="c1",
                               tool_name="read_file", meta={"ok": True})
    db.update_harness_turn_meta(turn["id"], {"reminder": "step 3; context 12%"})
    [stored] = db.list_harness_turns(sid)
    assert stored["meta"] == {"ok": True, "reminder": "step 3; context 12%"}
    with pytest.raises(LookupError):
        db.update_harness_turn_meta(999_999, {"x": 1})


# -- inbox ---------------------------------------------------------------------


def test_the_inbox_is_taken_exactly_once_in_arrival_order(db):
    sid = make_session(db)["id"]
    other = make_session(db)["id"]
    first = db.add_harness_inbox(sid, "also check the docs", created_by="alice")
    second = db.add_harness_inbox(sid, "[Workspace rolled back]", kind="note")
    db.add_harness_inbox(other, "not yours")
    assert db.pending_harness_inbox(sid) == 2

    taken = db.take_harness_inbox(sid)
    assert [m["id"] for m in taken] == [first, second]
    assert [m["kind"] for m in taken] == ["user", "note"]
    assert taken[0]["created_by"] == "alice" and taken[1]["created_by"] is None
    assert all(m["consumed_at"] for m in taken)
    assert db.take_harness_inbox(sid) == []
    assert db.pending_harness_inbox(sid) == 0
    assert db.pending_harness_inbox(other) == 1
    with pytest.raises(ValueError):
        db.add_harness_inbox(sid, "x", kind="system")


# -- compaction ----------------------------------------------------------------


def _history(db: Database, sid: str) -> list[dict]:
    """0 user, 1 assistant(calls c1), 2 tool c1, 3 assistant, 4 user,
    5 assistant(calls c2), 6 tool c2."""
    db.add_harness_turn(sid, "user", content="fix the bug")
    db.add_harness_turn(sid, "assistant", content="", tool_calls=[call("c1")],
                        usage={"prompt_tokens": 10})
    db.add_harness_turn(sid, "tool", content="file text", tool_call_id="c1",
                        tool_name="read_file", meta={"ok": True})
    db.add_harness_turn(sid, "assistant", content="found it")
    db.add_harness_turn(sid, "user", content="now test it")
    db.add_harness_turn(sid, "assistant", content="", tool_calls=[call("c2", "run_shell")],
                        reasoning_content="run pytest")
    db.add_harness_turn(sid, "tool", content="x" * 5000, tool_call_id="c2",
                        tool_name="run_shell", latency_ms=1500,
                        meta={"ok": False, "reminder": "step 6"})
    return db.list_harness_turns(sid)


def test_compaction_writes_summary_copies_and_epoch_together(db):
    sid = make_session(db)["id"]
    db.update_harness_session(sid, last_prompt_tokens=25_600, last_call_epoch=0)
    turns = _history(db, sid)
    tail = [turns[5], turns[6]]
    meta = {"covers_from_step": 0, "covers_through_step": 4,
            "tokens_before": 25_600, "tokens_after_estimate": 3_000,
            "summary_source": "model"}

    compaction = db.add_harness_compaction(
        sid, "<compaction_summary covers_steps=\"0-4\">...</compaction_summary>",
        meta, [tail[1]["id"], tail[0]["id"]],   # order given does not matter
        overrides={tail[1]["id"]: {"content": "head ... tail [spilled]",
                                   "meta": {"spilled_to": "0006-run_shell-abc123.txt"}}})

    assert compaction["role"] == "compaction" and compaction["step_index"] == 7
    assert compaction["meta"] == meta
    after = db.list_harness_turns(sid, after_step=7)
    assert [t["meta"]["copied_from_step"] for t in after] == [5, 6]
    assistant_copy, tool_copy = after
    assert assistant_copy["tool_calls"] == tail[0]["tool_calls"]
    assert assistant_copy["reasoning_content"] == "run pytest"
    assert tool_copy["content"] == "head ... tail [spilled]"
    assert tool_copy["meta"] == {"ok": False, "reminder": "step 6",
                                 "spilled_to": "0006-run_shell-abc123.txt",
                                 "copied_from_step": 6}
    assert (tool_copy["tool_call_id"], tool_copy["tool_name"],
            tool_copy["latency_ms"]) == ("c2", "run_shell", 1500)
    # The originals are untouched: history stays complete and append-only.
    assert db.list_harness_turns(sid, through_step=6) == turns
    session = db.get_harness_session(sid)
    assert session["prefix_epoch"] == 1
    assert session["last_prompt_tokens"] is None and session["last_call_epoch"] is None


@pytest.mark.parametrize("bad", ["missing_turn", "other_session"])
def test_a_compaction_with_a_bad_turn_id_writes_nothing(db, bad):
    """The bad id is found after the compaction turn row was inserted, so
    only a rollback can leave the history as it was."""
    sid = make_session(db)["id"]
    db.update_harness_session(sid, last_prompt_tokens=25_600, last_call_epoch=0)
    turns = _history(db, sid)
    stranger = make_session(db)["id"]
    foreign = db.add_harness_turn(stranger, "user", content="elsewhere")
    bad_id = 999_999 if bad == "missing_turn" else foreign["id"]

    with pytest.raises(ValueError, match="is not a turn of session"):
        db.add_harness_compaction(sid, "summary", {"summary_source": "model"},
                                  [turns[5]["id"], bad_id, turns[6]["id"]])

    assert db.list_harness_turns(sid) == turns
    assert db.list_harness_turns(stranger) == [foreign]
    session = db.get_harness_session(sid)
    assert session["prefix_epoch"] == 0
    assert (session["last_prompt_tokens"], session["last_call_epoch"]) == (25_600, 0)
    # The connection is usable afterwards (the transaction was rolled back).
    assert db.add_harness_turn(sid, "user", content="next")["step_index"] == 7


def test_a_compaction_that_fails_after_its_copies_writes_nothing(db):
    """Fail at the LAST statement: the summary and both copies are already
    inserted when the epoch bump finds no session row (turns exist for an
    id that has no session, which only a broken caller could produce)."""
    ghost = "hs_ghost"
    for content in ("a", "b", "c"):
        db.add_harness_turn(ghost, "user", content=content)
    turns = db.list_harness_turns(ghost)

    with pytest.raises(LookupError, match="not found"):
        db.add_harness_compaction(ghost, "summary", {"summary_source": "model"},
                                  [turns[1]["id"], turns[2]["id"]])

    assert db.list_harness_turns(ghost) == turns
    assert db.add_harness_turn(ghost, "user", content="d")["step_index"] == 3


def test_compaction_argument_checks(db):
    sid = make_session(db)["id"]
    turns = _history(db, sid)
    with pytest.raises(ValueError, match="more than once"):
        db.add_harness_compaction(sid, "s", {}, [turns[1]["id"], turns[1]["id"]])
    with pytest.raises(ValueError, match="not being copied"):
        db.add_harness_compaction(sid, "s", {}, [], overrides={turns[1]["id"]: {"content": "x"}})
    with pytest.raises(ValueError, match="only content and meta"):
        db.add_harness_compaction(sid, "s", {}, [turns[1]["id"]],
                                  overrides={turns[1]["id"]: {"role": "user"}})
    assert db.list_harness_turns(sid) == turns


# -- checkpoints ---------------------------------------------------------------


def test_checkpoint_rows_round_trip(db):
    sid = make_session(db)["id"]
    db.add_harness_checkpoint({
        "id": "ckpt_b", "session_id": sid, "step_index": 5,
        "git_ref": f"refs/manifold/checkpoints/{sid}/5", "base_commit": None,
        "commit_sha": "b" * 40, "files_changed": [["M", "app.py"]], "kind": "auto"})
    db.add_harness_checkpoint({
        "id": "ckpt_a", "session_id": sid, "step_index": 1,
        "git_ref": f"refs/manifold/checkpoints/{sid}/1", "base_commit": "c" * 40,
        "commit_sha": "a" * 40, "kind": "pre_rollback"})
    assert [c["id"] for c in db.list_harness_checkpoints(sid)] == ["ckpt_a", "ckpt_b"]
    got = db.get_harness_checkpoint("ckpt_b")
    assert got["files_changed"] == [["M", "app.py"]]
    assert got["base_commit"] is None            # the repo had no commits
    assert db.get_harness_checkpoint("ckpt_a")["files_changed"] is None   # not recorded
    assert db.get_harness_checkpoint("ckpt_missing") is None
    with pytest.raises(ValueError):
        db.add_harness_checkpoint({"id": "x", "session_id": sid, "step_index": 1,
                                   "git_ref": "r", "commit_sha": "s", "kind": "manual"})


# -- fork ----------------------------------------------------------------------


def _fork_history(db: Database, sid: str) -> list[dict]:
    """0 user, 1 assistant(a, b), 2 tool a, 3 tool b, 4 assistant,
    5 user, 6 assistant(c), 7 tool c."""
    db.add_harness_turn(sid, "user", content="start")
    db.add_harness_turn(sid, "assistant", tool_calls=[call("a"), call("b")],
                        usage={"prompt_tokens": 100, "completion_tokens": 9},
                        meta={"reminder": "step 1"})
    db.add_harness_turn(sid, "tool", content="A", tool_call_id="a", tool_name="read_file")
    db.add_harness_turn(sid, "tool", content="B", tool_call_id="b", tool_name="read_file")
    db.add_harness_turn(sid, "assistant", content="read both")
    db.add_harness_turn(sid, "user", content="edit it")
    db.add_harness_turn(sid, "assistant", tool_calls=[call("c", "edit_file")])
    db.add_harness_turn(sid, "tool", content="diff", tool_call_id="c", tool_name="edit_file")
    return db.list_harness_turns(sid)


@pytest.mark.parametrize("from_step,expected", [
    (0, 0), (1, 0), (2, 0), (3, 3), (4, 4), (5, 5), (6, 5), (7, 7), (100, 7),
])
def test_fork_moves_to_a_coherent_step(db, from_step, expected):
    sid = make_session(db)["id"]
    turns = _fork_history(db, sid)
    assert coherent_fork_step(turns, from_step) == expected


def test_a_fork_copies_history_prefix_and_checkpoints_through_its_step(db, store):
    parent = make_session(db, status="completed", created_by="alice",
                          token_budget=50_000, spend_limit_usd=5.0)
    sid = parent["id"]
    db.update_harness_session(sid, tokens_used=9_000, last_prompt_tokens=8_000,
                              last_call_epoch=0, last_error="old", steps_this_run=4)
    turns = _fork_history(db, sid)
    for step in (1, 6):
        db.add_harness_checkpoint({
            "id": f"ckpt_p{step}", "session_id": sid, "step_index": step,
            "git_ref": f"refs/manifold/checkpoints/{sid}/{step}",
            "base_commit": "c" * 40, "commit_sha": f"{step}" * 40,
            "files_changed": [["M", "f.py"]], "kind": "auto"})
    db.add_harness_inbox(sid, "pending for the parent")

    fork, effective = store.fork(sid, 2, created_by="bob")

    assert effective == 0                       # step 2 splits the a/b group
    fork, effective = store.fork(sid, 3, created_by="bob")
    assert effective == 3
    assert fork["status"] == "idle" and fork["status_reason"] is None
    assert fork["parent_session_id"] == sid and fork["forked_from_step"] == 3
    assert fork["created_by"] == "bob"
    assert fork["title"] == "Fix the failing tests (fork at step 3)"
    # The prefix is shared byte for byte, and so are workspace and settings.
    for key in ("system_prompt", "tools_json", "system_prompt_hash", "tool_mode",
                "model_ref", "workspace_kind", "sandbox", "context_window",
                "gated_classes", "mcp_servers", "token_budget", "spend_limit_usd"):
        assert fork[key] == parent[key], key
    # The parent's run counters do not carry over.
    assert fork["tokens_used"] == 0 and fork["steps_this_run"] == 0
    assert fork["last_prompt_tokens"] is None and fork["last_error"] is None
    assert fork["run_seq"] == 0

    copied = db.list_harness_turns(fork["id"])
    strip = ("id", "session_id")
    assert ([{k: v for k, v in t.items() if k not in strip} for t in copied]
            == [{k: v for k, v in t.items() if k not in strip} for t in turns[:4]])
    ckpts = db.list_harness_checkpoints(fork["id"])
    assert [c["step_index"] for c in ckpts] == [1]
    assert ckpts[0]["id"] != "ckpt_p1"
    assert (ckpts[0]["git_ref"], ckpts[0]["commit_sha"]) == (
        f"refs/manifold/checkpoints/{sid}/1", "1" * 40)
    assert db.pending_harness_inbox(fork["id"]) == 0
    assert db.add_harness_turn(fork["id"], "user", content="go")["step_index"] == 4
    assert db.list_harness_turns(sid) == turns      # the parent is untouched


def test_a_fork_never_splits_a_compaction_from_its_kept_tail(db):
    sid = make_session(db)["id"]
    turns = _history(db, sid)                       # steps 0..6
    db.add_harness_compaction(sid, "summary", {"summary_source": "model"},
                              [turns[5]["id"], turns[6]["id"]])   # 7 + copies 8, 9
    db.add_harness_turn(sid, "assistant", content="all green")    # 10
    history = db.list_harness_turns(sid)
    assert coherent_fork_step(history, 7) == 6
    assert coherent_fork_step(history, 8) == 6
    assert coherent_fork_step(history, 9) == 9
    assert coherent_fork_step(history, 10) == 10


def test_a_fork_cannot_end_inside_an_unanswered_tool_group(db):
    sid = make_session(db)["id"]
    db.add_harness_turn(sid, "user", content="go")
    db.add_harness_turn(sid, "assistant", tool_calls=[call("a"), call("b")])
    db.add_harness_turn(sid, "tool", content="A", tool_call_id="a", tool_name="read_file")
    history = db.list_harness_turns(sid)
    assert coherent_fork_step(history, 2) == 0
    assert coherent_fork_step(history, -1) is None
    assert coherent_fork_step([], 3) is None
    only_group = [t for t in history if t["step_index"] >= 1]
    assert coherent_fork_step(only_group, 2) is None


def test_fork_errors(db, store):
    with pytest.raises(SessionNotFound):
        store.fork("hs_missing", 0, created_by="bob")
    empty = make_session(db)["id"]
    with pytest.raises(ValueError, match="no complete step"):
        store.fork(empty, 0, created_by="bob")


# -- restart recovery and dangling tool calls --------------------------------------


def _interrupted_session(db: Database, *, status: str = "running") -> str:
    """A run that died mid-batch. Step 1 made call "c3" earlier (finished).
    Step 3 made c1, c2, c3: c1 finished, c2 had started (with a recorded
    process), c3 had not started - but an OLD tool_started for the same id
    exists from step 1, which must not count (DESIGN 20.9)."""
    sid = make_session(db, status=status)["id"]
    db.add_harness_turn(sid, "user", content="go")
    db.add_harness_turn(sid, "assistant", tool_calls=[call("c3")])
    db.add_harness_event(sid, "assistant_turn", {"step_index": 1})
    db.add_harness_event(sid, "tool_started", {"call_id": "c3", "name": "read_file",
                                               TOOL_EVENT_STEP_KEY: 1})
    db.add_harness_turn(sid, "tool", content="old", tool_call_id="c3", tool_name="read_file")
    db.add_harness_event(sid, "tool_result", {"call_id": "c3", "ok": True,
                                              TOOL_EVENT_STEP_KEY: 1})
    db.add_harness_turn(sid, "assistant", tool_calls=[
        call("c1"), call("c2", "run_shell", '{"command":"pytest"}'), call("c3", "edit_file")])
    db.add_harness_event(sid, "assistant_turn", {"step_index": 3})
    db.add_harness_event(sid, "tool_started", {"call_id": "c1", "name": "read_file",
                                               TOOL_EVENT_STEP_KEY: 3})
    db.add_harness_turn(sid, "tool", content="text", tool_call_id="c1", tool_name="read_file")
    db.add_harness_event(sid, "tool_result", {"call_id": "c1", "ok": True,
                                              TOOL_EVENT_STEP_KEY: 3})
    db.add_harness_event(sid, "tool_started", {
        "call_id": "c2", "name": "run_shell", TOOL_EVENT_STEP_KEY: 3,
        "pid": 4242, "pgid": 4242, "lstart": "Thu Dec 11 10:00:00 2026"})
    return sid


def test_recover_after_restart_pauses_expires_and_repairs_honestly(db, store):
    running = _interrupted_session(db)
    waiting = make_session(db, status="waiting_approval")["id"]
    idle = make_session(db, status="idle")["id"]
    run_card = db.create_approval(f"harness:{running}", 3, "shell_mutating", {"tool": "run_shell"})
    wait_card = db.create_approval(f"harness:{waiting}", 0, "gpu_spend", {"tool": "manifold_ops"})
    autopilot_run = db.create_agent_run(goal="Launch a GPU.", brain_instance_id="i-1",
                                        brain_model="m", max_steps=5)
    autopilot_card = db.create_approval(autopilot_run, 1, "launch_gpu", {})

    recovered = store.recover_after_restart()

    assert sorted(recovered) == sorted([running, waiting])
    for sid in (running, waiting):
        s = db.get_harness_session(sid)
        assert (s["status"], s["status_reason"]) == ("paused", RESTART_CAUSE)
    assert db.get_harness_session(idle)["status"] == "idle"
    assert db.get_approval(run_card)["status"] == "expired"
    assert db.get_approval(wait_card)["status"] == "expired"
    assert db.get_approval(autopilot_card)["status"] == "pending"   # not ours
    # One harness_approval_expired audit row per expired card, as the gate
    # writes for its own expiries (review finding conf20); none for the
    # Autopilot card.
    expired_rows = [json.loads(row["detail"]) for row in db.list_audit()
                    if row["action"] == "harness_approval_expired"]
    assert sorted(row["approval_id"] for row in expired_rows) == sorted(
        [run_card, wait_card])
    assert {row["reason"] for row in expired_rows} == {RESTART_CAUSE}

    turns = db.list_harness_turns(running)
    synthetic = [t for t in turns if t["meta"].get("synthetic")]
    assert [t["tool_call_id"] for t in synthetic] == ["c2", "c3"]   # call order
    c2, c3 = synthetic
    assert c2["content"] == (
        TEXT_RESTARTED_WHILE_RUNNING + " Its process group 4242 was recorded; "
        "whether it is still running is unknown.")
    assert c2["meta"]["ok"] is None                # it may have finished
    assert c2["meta"]["process"] == {"pid": 4242, "pgid": 4242,
                                     "lstart": "Thu Dec 11 10:00:00 2026"}
    assert c2["tool_name"] == "run_shell"
    assert c3["content"] == ("Not run: the session was interrupted "
                             "(interrupted_by_restart) before this tool started.")
    assert c3["meta"]["ok"] is False and c3["meta"]["started"] is False

    events = db.harness_events_after(running)
    kinds = [e["kind"] for e in events]
    assert kinds[-4:] == ["approval_decided", "tool_result", "tool_result", "session_status"]
    assert events[-4]["data"] == {"approval_id": run_card, "status": "expired"}
    assert events[-1]["data"] == {"status": "paused", "reason": RESTART_CAUSE}
    assert events[-3]["data"]["synthetic"] == RESTART_CAUSE
    assert events[-3]["data"][TOOL_EVENT_STEP_KEY] == 3
    assert [e["kind"] for e in db.harness_events_after(idle)] == []

    # A second pass finds nothing left to recover.
    assert store.recover_after_restart() == []


def test_recovery_reports_what_kill_leftover_found(db):
    seen: list[dict] = []

    def kill_leftover(event_data: dict) -> str | None:
        seen.append(event_data)
        return "A leftover process group 4242 was still running and was killed."

    store = HarnessStore(db, kill_leftover=kill_leftover)
    sid = _interrupted_session(db)
    store.recover_after_restart()

    assert [d["call_id"] for d in seen] == ["c2"]          # only the started call
    assert seen[0]["pgid"] == 4242
    c2 = next(t for t in db.list_harness_turns(sid) if t["tool_call_id"] == "c2"
              and t["meta"].get("synthetic"))
    assert c2["content"] == (TEXT_RESTARTED_WHILE_RUNNING + " A leftover process "
                             "group 4242 was still running and was killed.")
    assert c2["meta"]["leftover"].startswith("A leftover process group")


def test_a_failing_kill_leftover_reads_as_unknown(db):
    def kill_leftover(event_data: dict) -> str | None:
        raise OSError("ps failed")

    sid = _interrupted_session(db)
    HarnessStore(db, kill_leftover=kill_leftover).recover_after_restart()
    c2 = next(t for t in db.list_harness_turns(sid) if t["tool_call_id"] == "c2"
              and t["meta"].get("synthetic"))
    assert c2["content"].endswith("whether it is still running is unknown.")
    assert db.get_harness_session(sid)["status"] == "paused"


def test_a_user_interrupt_words_each_call_by_what_is_known(db, store):
    sid = make_session(db, status="running")["id"]
    db.add_harness_turn(sid, "user", content="go")
    db.add_harness_turn(sid, "assistant", tool_calls=[
        call("k1", "run_shell"), call("k2", "run_shell"),
        call("k3", "mcp__github__create_issue"), call("k4", "edit_file")])
    db.add_harness_event(sid, "assistant_turn", {"step_index": 1})
    db.add_harness_event(sid, "tool_started", {"call_id": "k1", "name": "run_shell",
                                               TOOL_EVENT_STEP_KEY: 1, "pgid": 77})
    # No step key: placed by position, after step 1's assistant_turn event.
    db.add_harness_event(sid, "tool_started", {"call_id": "k2", "name": "run_shell"})
    db.add_harness_event(sid, "tool_started", {"call_id": "k3",
                                               "name": "mcp__github__create_issue",
                                               TOOL_EVENT_STEP_KEY: 1})

    inserted = store.repair_dangling_tool_calls(
        sid, USER_INTERRUPT_CAUSE, stop_confirmed={"k1": True, "k3": True})

    assert inserted == 4
    by_call = {t["tool_call_id"]: t for t in db.list_harness_turns(sid) if t["role"] == "tool"}
    assert by_call["k1"]["content"] == TEXT_INTERRUPTED_STOPPED
    assert by_call["k1"]["meta"]["ok"] is False
    assert by_call["k2"]["content"] == TEXT_INTERRUPTED_STOP_UNKNOWN
    assert by_call["k2"]["meta"]["ok"] is None
    # An MCP call is never reported stopped: the server has the request.
    assert by_call["k3"]["content"] == (
        TEXT_INTERRUPTED_STOP_UNKNOWN + " The request had already been sent "
        "to github; it may still complete there.")
    assert by_call["k4"]["content"] == ("Not run: the session was interrupted "
                                        "(interrupted_by_user) before this tool started.")
    assert all(t["meta"]["synthetic"] == USER_INTERRUPT_CAUSE for t in by_call.values())
    assert store.repair_dangling_tool_calls(sid, USER_INTERRUPT_CAUSE) == 0


def test_a_finished_tool_whose_turn_was_lost_is_not_called_unrun(db, store):
    sid = make_session(db, status="running")["id"]
    db.add_harness_turn(sid, "assistant", tool_calls=[call("f1", "run_shell")])
    db.add_harness_event(sid, "tool_started", {"call_id": "f1", TOOL_EVENT_STEP_KEY: 0})
    db.add_harness_event(sid, "tool_result", {"call_id": "f1", "ok": True,
                                              "summary": "exit 0",
                                              TOOL_EVENT_STEP_KEY: 0})
    assert store.repair_dangling_tool_calls(sid, RESTART_CAUSE) == 1
    [tool] = [t for t in db.list_harness_turns(sid) if t["role"] == "tool"]
    assert tool["content"] == ("This tool succeeded, but its full result was not "
                               "saved before the session was interrupted "
                               "(interrupted_by_restart). Its recorded summary: exit 0")
    assert tool["meta"]["ok"] is True


def test_repair_with_nothing_dangling_does_nothing(db, store):
    sid = make_session(db)["id"]
    assert store.repair_dangling_tool_calls(sid, RESTART_CAUSE) == 0
    db.add_harness_turn(sid, "user", content="hi")
    db.add_harness_turn(sid, "assistant", content="hello")
    assert store.repair_dangling_tool_calls(sid, RESTART_CAUSE) == 0
    assert len(db.list_harness_turns(sid)) == 2


# -- events, approvals ------------------------------------------------------------


def test_pruning_deletes_only_delta_rows(db):
    sid = make_session(db)["id"]
    other = make_session(db)["id"]
    ids = {}
    for kind in ("turn_started", "reasoning_delta", "text_delta", "tool_started",
                 "tool_output_delta", "assistant_turn"):
        ids[kind] = db.add_harness_event(sid, kind, {"text": kind})
    later_delta = db.add_harness_event(sid, "text_delta", {"text": "later"})
    other_delta = db.add_harness_event(other, "text_delta", {"text": "theirs"})

    assert db.prune_harness_deltas(sid, ids["assistant_turn"]) == 3
    left = db.harness_events_after(sid)
    assert [e["kind"] for e in left] == ["turn_started", "tool_started",
                                         "assistant_turn", "text_delta"]
    assert left[-1]["id"] == later_delta and left[-1]["data"] == {"text": "later"}
    assert [e["id"] for e in db.harness_events_after(other)] == [other_delta]
    assert db.harness_events_after(sid, after_id=ids["tool_started"], limit=1)[0][
        "kind"] == "assistant_turn"
    assert [e["kind"] for e in db.harness_events_by_kind(sid, ("tool_started",))] == [
        "tool_started"]


def test_pending_approvals_show_the_harness_session_title(db):
    autopilot_run = db.create_agent_run(goal="Launch a GPU.", brain_instance_id="i-1",
                                        brain_model="m", max_steps=5)
    db.create_approval(autopilot_run, 1, "launch_gpu", {"instance_type": "gpu_1x_a10"})
    db.create_approval("autowake:qwen", 0, "launch_gpu", {})
    session = make_session(db, title="Refactor the dispatcher")
    harness_card = db.create_approval(f"harness:{session['id']}", 2, "shell_mutating",
                                      {"tool": "run_shell", "preview": {"command": "make"}})
    # A run id that only LOOKS like a harness id must not borrow a title.
    db.create_approval(f"harness:{session['id']}x", 0, "file_write", {})

    # The pre-phase query, verbatim: Autopilot rows must be byte-identical.
    old = [dict(r) for r in db._execute(
        """SELECT a.*, r.goal AS run_goal FROM approvals a
           LEFT JOIN agent_runs r ON a.run_id = r.id
           WHERE a.status = 'pending' ORDER BY a.created_at""").fetchall()]
    rows = db.pending_approvals()

    assert [r["id"] for r in rows] == [r["id"] for r in old]
    by_run = {r["run_id"]: r for r in rows}
    old_autopilot = next(r for r in old if r["run_id"] == autopilot_run)
    assert by_run[autopilot_run] == {**old_autopilot,
                                     "args": {"instance_type": "gpu_1x_a10"}}
    assert list(by_run[autopilot_run]) == list(old_autopilot)
    assert by_run[autopilot_run]["run_goal"] == "Launch a GPU."
    assert by_run["autowake:qwen"]["run_goal"] is None
    assert by_run[f"harness:{session['id']}"]["run_goal"] == "Refactor the dispatcher"
    assert by_run[f"harness:{session['id']}"]["id"] == harness_card
    assert by_run[f"harness:{session['id']}x"]["run_goal"] is None


def test_expiring_harness_approvals_touches_only_that_session(db):
    one = make_session(db)["id"]
    two = make_session(db)["id"]
    mine = db.create_approval(f"harness:{one}", 1, "file_write", {})
    decided = db.create_approval(f"harness:{one}", 2, "file_write", {})
    db.decide_approval(decided, "approved")
    theirs = db.create_approval(f"harness:{two}", 1, "file_write", {})

    assert db.expire_harness_approvals(one) == 1
    assert db.get_approval(mine)["status"] == "expired"
    assert db.get_approval(mine)["decided_at"]
    assert db.get_approval(decided)["status"] == "approved"
    assert db.get_approval(theirs)["status"] == "pending"
    assert db.expire_harness_approvals(one) == 0
