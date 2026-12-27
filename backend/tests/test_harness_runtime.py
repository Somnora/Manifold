"""Phase 119: the harness runtime (app/harness/runtime.py), end to end.

Every test drives HarnessRuntime itself: a ScriptedModel plays the model
behind a FakeGateway (real Plan/Attempt/RouteError types), the tools run
for real on temp git repositories (host sandbox), and the database is a
temp SQLite file. No network, no Docker, no SSH, no app.

Covered (the brief's gate list plus the runtime's own rules): spill and
the @scratch pointer; compaction under a small window followed by a
successful call; summarizer failures; parallel read-only calls with
serialized edits and call-order persistence; reasoning-then-text streaming;
interrupts mid-generation and mid-shell; a restart (graceful stop and a
crash) and resume; approvals approve / deny / expire; fallback parsing and
repair; the native-to-fallback switch; budgets; steering; fork; rollback
sharing rules; the spend limit; truncation detection; retry_after; the
context-overflow retry; session creation checks, visibility, model info,
pinned files, MCP tools and a guarded GPU launch.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from app.gateway_middleware import estimate_tokens
from app.gateway_router import RouteError
from app.harness import HarnessError
from app.harness.persistence import (
    TEXT_INTERRUPTED_STOPPED,
    TEXT_RESTARTED_WHILE_RUNNING,
)
from app.harness.prompts import FALLBACK_PROTOCOL, INTERRUPTED_CONTINUE_NOTE
from app.harness.workspace import (
    LocalWorkspaceAdapter,
    read_process_start_time,
    scratch_dir_for,
)
from tests.harness_support import (
    EventLog,
    FakeGateway,
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
    wait_until,
)

ADMIN = {"principal": "root-admin", "role": "admin"}
APP_PY = "def add(a, b):\n    return a + b\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    return make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n", "app.py": APP_PY,
        "a.txt": "alpha\n", "b.txt": "bravo\n", "c.txt": "charlie\n", "d.txt": "delta\n",
    })


@pytest.fixture
async def runtimes():
    """make(tmp_path, model, **overrides) -> HarnessRuntime; all stopped and
    their databases closed at the end."""
    made = []

    def make(tmp_path, model=None, **overrides):
        runtime = build_runtime(tmp_path, model, **overrides)
        made.append(runtime)
        return runtime
    yield make
    for runtime in made:
        await runtime.stop()
    closed = set()
    for runtime in made:
        if id(runtime.db) not in closed:
            closed.add(id(runtime.db))
            runtime.db.close()


def local(repo) -> dict:
    return {"workspace_kind": "local", "workspace_root": str(repo)}


async def start(runtime, message: str, **req) -> str:
    view = await runtime.create_session({"model": "scripted", **req}, **ADMIN)
    await runtime.send_message(view["id"], message, **ADMIN)
    return view["id"]


def turns_of(runtime, sid: str) -> list[dict]:
    return runtime.db.list_harness_turns(sid)


def tool_turns(runtime, sid: str) -> list[dict]:
    return [t for t in turns_of(runtime, sid) if t["role"] == "tool"]


def pending(runtime, sid: str) -> list[dict]:
    return [a for a in runtime.db.pending_approvals() if a["run_id"] == f"harness:{sid}"]


async def decide_next(runtime, sid: str, status: str) -> dict:
    card = (await wait_until(lambda: pending(runtime, sid)))[0]
    runtime.db.decide_approval(card["id"], status)
    return card


# == spill ================================================================================


async def test_spilled_output_is_readable_through_its_scratch_pointer(tmp_path, repo, runtimes):
    (repo / "big.txt").write_text("".join(f"needle line {i:03d}\n" for i in range(150)))
    pointer = re.compile(r'read_file\(path="(@scratch/[^"]+)", start_line=(\d+), end_line=(\d+)\)')

    def follow_pointer(payload):
        found = pointer.search(payload["messages"][-1]["content"])
        assert found, "the spilled result carries an exact read_file pointer"
        return Reply(tool_calls=[call("read_file", {"path": found.group(1),
                                                    "start_line": int(found.group(2)),
                                                    "end_line": int(found.group(3))})])

    model = ScriptedModel([
        Reply(tool_calls=[call("grep_search", {"pattern": "needle", "max_results": 150})]),
        follow_pointer,
        Reply(content="Found them."),
    ])
    runtime = runtimes(tmp_path, model, spill_threshold_bytes=600, spill_head_lines=5,
                       spill_tail_lines=5)
    sid = await start(runtime, "find the needles", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    grep_turn, read_turn = tool_turns(runtime, sid)
    name = grep_turn["meta"]["spilled_to"]
    assert len(grep_turn["content"].encode()) < 2000
    assert f"@scratch/{name}" in grep_turn["content"]
    saved = (scratch_dir_for(runtime.scratch_root, sid) / name).read_text()
    assert saved.count("needle line") == 150
    # The pointer named lines 6..: read_file returned exactly those, unspilled.
    assert read_turn["meta"]["ok"] is True and "spilled_to" not in read_turn["meta"]
    assert "needle line 005" in read_turn["content"]
    assert "needle line 004" not in read_turn["content"]


# == compaction =========================================================================


def _shrink_on_call(runtime, holder, reply: Reply, fraction: float = 0.9):
    """A scripted reply that, when its request arrives, shrinks the session's
    window so the NEXT request is over the compaction threshold."""
    def respond(payload):
        tokens = estimate_tokens(payload)
        runtime.db.update_harness_session(holder["sid"],
                                          context_window=int(tokens / 0.78 * fraction))
        return reply
    return respond


async def _compacting_session(tmp_path, repo, runtimes, *, summaries=(), final=None):
    (repo / "long.txt").write_text("".join(f"row {i:03d} of a long file\n" for i in range(120)))
    holder: dict = {}
    model = ScriptedModel(summaries=summaries)
    runtime = runtimes(tmp_path, model, keep_recent_turns=2)
    model.push(
        Reply(tool_calls=[call("read_file", {"path": "long.txt"})]),
        _shrink_on_call(runtime, holder, Reply(tool_calls=[call("read_file",
                                                                {"path": "README.md"})])),
        final or Reply(content="Done after compaction."))
    view = await runtime.create_session({"model": "scripted", **local(repo),
                                         "context_window": 1_000_000,
                                         "max_output_tokens": 256}, **ADMIN)
    holder["sid"] = view["id"]
    await runtime.send_message(view["id"], "read long.txt", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    return runtime, model, view["id"], row


async def test_compaction_under_a_small_window_is_followed_by_a_successful_call(
        tmp_path, repo, runtimes):
    runtime, model, sid, row = await _compacting_session(tmp_path, repo, runtimes)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    compaction = next(t for t in turns_of(runtime, sid) if t["role"] == "compaction")
    assert compaction["meta"]["summary_source"] == "model"
    assert compaction["meta"]["trigger"] == "threshold"
    assert compaction["content"].startswith('<compaction_summary covers_steps="0-')
    assert "## Goal\nThe scripted goal." in compaction["content"]
    # The call after the compaction succeeded and fit in the shrunken window.
    last = model.payloads[-1]
    assert last["messages"][1]["content"].startswith("<compaction_summary")
    assert estimate_tokens(last) < row["context_window"]
    assert row["prefix_epoch"] == 1 and row["last_prompt_tokens"] is not None
    # The summarizer got the transcript and a bounded max_tokens (DESIGN 20.7).
    assert model.summary_payloads[0]["max_tokens"] == 256
    assert "TOOL RESULT read_file" in model.summary_payloads[0]["messages"][1]["content"]


@pytest.mark.parametrize("summary", [
    Reply(error="summarizer exploded", status=500),
    Reply(content="## Goal\nhalf a summ", finish="length"),
    Reply(content="", finish="stop"),
    Reply(content="<think>only thinking</think>", finish="stop"),
], ids=["error", "length", "empty", "think-only"])
async def test_a_failed_summary_falls_back_to_the_mechanical_digest(
        tmp_path, repo, runtimes, summary):
    runtime, model, sid, row = await _compacting_session(tmp_path, repo, runtimes,
                                                         summaries=[summary])
    assert row["status"] == "completed"
    compaction = next(t for t in turns_of(runtime, sid) if t["role"] == "compaction")
    assert compaction["meta"]["summary_source"] == "fallback"
    assert "built mechanically" in compaction["content"]
    assert "read_file" in compaction["content"]


# == parallel tools =====================================================================


class SlowReadAdapter(LocalWorkspaceAdapter):
    """Records when each read starts and ends (every read takes 0.3 s) and
    when each write happens."""

    def __init__(self, root, log):
        super().__init__(root)
        self.log = log

    async def read_bytes(self, path, *, max_bytes):
        started = time.monotonic()
        await asyncio.sleep(0.3)
        data = await super().read_bytes(path, max_bytes=max_bytes)
        self.log.append((os.path.basename(path), started, time.monotonic()))
        return data

    async def write_text(self, path, text):
        self.log.append(("write:" + os.path.basename(path), time.monotonic(), None))
        await super().write_text(path, text)


async def test_read_only_calls_overlap_edits_serialize_and_results_keep_call_order(
        tmp_path, repo, runtimes):
    log: list = []
    model = ScriptedModel([
        Reply(tool_calls=[
            call("read_file", {"path": "a.txt"}, id="r_a"),
            call("read_file", {"path": "b.txt"}, id="r_b"),
            call("read_file", {"path": "c.txt"}, id="r_c"),
            call("edit_file", {"path": "d.txt", "old_text": "delta", "new_text": "DELTA"},
                 id="e_d"),
            call("read_file", {"path": "d.txt"}, id="r_d"),
        ]),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model,
                       adapter_factory=lambda s: SlowReadAdapter(s["workspace_root"], log))
    sid = await start(runtime, "read and edit", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"

    reads = {name: (s, e) for name, s, e in log if name in ("a.txt", "b.txt", "c.txt")}
    assert len(reads) == 3
    assert max(s for s, _ in reads.values()) < min(e for _, e in reads.values()), \
        "the three reads ran concurrently"
    (written,) = [s for name, s, _ in log if name == "write:d.txt"]
    assert written >= max(e for _, e in reads.values()), "the edit waited for the reads"
    last_read_of_d = max(s for name, s, _ in log if name == "d.txt")
    assert last_read_of_d >= written, "the read after the edit ran after it"
    results = tool_turns(runtime, sid)
    assert [t["tool_call_id"] for t in results] == ["r_a", "r_b", "r_c", "e_d", "r_d"]
    assert "DELTA" in results[-1]["content"], "the read after the edit saw it"
    assert [t["meta"]["ok"] for t in results] == [True] * 5


# == streaming ===========================================================================


async def test_reasoning_streams_before_text_and_is_replayed_to_local_engines(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(reasoning="Let me think about which file to open first.",
              tool_calls=[call("read_file", {"path": "README.md"})]),
        Reply(reasoning="It says hello.", content="The README says hello."),
    ])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "what does the readme say?", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    kinds = log.kinds(sid)
    last_turn = max(i for i, k in enumerate(kinds) if k == "turn_started")
    tail = kinds[last_turn:]
    assert "reasoning_delta" in tail and "text_delta" in tail
    assert max(i for i, k in enumerate(tail) if k == "reasoning_delta") < \
        min(i for i, k in enumerate(tail) if k == "text_delta")
    streamed = "".join(d["text"] for d in log.of("text_delta", sid))
    assert streamed == "The README says hello."
    final = [t for t in turns_of(runtime, sid) if t["role"] == "assistant"][-1]
    assert final["reasoning_content"] == "It says hello."
    # Delta rows are pruned once the turn row holds the text.
    assert not [e for e in runtime.db.harness_events_after(sid)
                if e["kind"].endswith("_delta")]
    # Reasoning is replayed between tool calls for an instance engine.
    replayed = model.payloads[1]["messages"][2]
    assert replayed["role"] == "assistant"
    assert replayed["reasoning_content"] == "Let me think about which file to open first."


async def test_reasoning_is_not_replayed_to_frontier_apis(tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(reasoning="Thinking.", tool_calls=[call("read_file", {"path": "README.md"})]),
        Reply(content="ok"),
    ])
    runtime = runtimes(tmp_path, model, gateway=FakeGateway(model, kind="api"))
    sid = await start(runtime, "go", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert "reasoning_content" not in model.payloads[1]["messages"][2]


# == interrupts ===========================================================================


async def test_interrupt_mid_generation_keeps_the_partial_reply_and_resume_continues(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="Here is the first half of my ",
                                 hang_after_content=True)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "explain", **local(repo))
    await asyncio.wait_for(model.hanging.wait(), 10)
    result = await runtime.interrupt(sid, **ADMIN)
    assert result == {"session_id": sid, "status": "paused",
                      "reason": "interrupted_by_user"}
    partial = [t for t in turns_of(runtime, sid) if t["role"] == "assistant"][-1]
    assert partial["meta"]["interrupted"] is True
    assert partial["content"] == "Here is the first half of my "
    assert partial["tool_calls"] is None
    row = runtime.db.get_harness_session(sid)
    assert row["tokens_estimated"] is True and row["last_prompt_tokens"] is None

    model.push(Reply(content="second half."))
    resumed = await runtime.resume(sid, **ADMIN)
    assert resumed["status"] == "running"
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    messages = model.payloads[-1]["messages"]
    assert messages[-2] == {"role": "assistant",
                            "content": "Here is the first half of my "}
    assert messages[-1]["content"].startswith(INTERRUPTED_CONTINUE_NOTE)
    audits = [r["action"] for r in runtime.db.list_audit()]
    assert "harness_session_interrupt" in audits and "harness_session_resume" in audits


async def test_interrupt_with_cancel_ends_the_session(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(hang=True)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    await asyncio.wait_for(model.hanging.wait(), 10)
    result = await runtime.interrupt(sid, cancel=True, **ADMIN)
    assert result["status"] == "cancelled"
    with pytest.raises(HarnessError) as refused:
        await runtime.send_message(sid, "more", **ADMIN)
    assert refused.value.status == 409


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


async def _shell_started(runtime, log: EventLog, sid: str) -> dict:
    return (await wait_until(lambda: [d for d in log.of("tool_started", sid)
                                      if d.get("process_started")]))[0]


async def test_interrupt_mid_shell_kills_the_process_group_and_says_so(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell",
                                                  {"command": "sleep 30; echo finished"})])])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "wait a while", **local(repo))
    card = await decide_next(runtime, sid, "approved")   # host floor: it asks
    assert card["action"] == "shell_mutating"
    started = await _shell_started(runtime, log, sid)
    assert started["process_kind"] == "local" and started["lstart"]
    assert _group_alive(started["pgid"])

    result = await runtime.interrupt(sid, **ADMIN)
    assert result["status"] == "paused" and result["reason"] == "interrupted_by_user"
    assert not _group_alive(started["pgid"])
    (synthetic,) = tool_turns(runtime, sid)
    assert synthetic["content"] == TEXT_INTERRUPTED_STOPPED
    assert synthetic["meta"]["stop_confirmed"] is True
    assert synthetic["meta"]["ok"] is False
    assert synthetic["meta"]["synthetic"] == "interrupted_by_user"
    assert synthetic["meta"]["process"]["pgid"] == started["pgid"]


# == restart ===============================================================================


async def test_restart_pauses_the_run_and_a_new_runtime_resumes_it(tmp_path, repo, runtimes):
    model_a = ScriptedModel([Reply(tool_calls=[
        call("run_shell", {"command": "sleep 30"}, id="sh1"),
        call("read_file", {"path": "README.md"}, id="rd1")])])
    runtime_a = runtimes(tmp_path, model_a)
    log = EventLog(runtime_a.db)
    sid = await start(runtime_a, "slow work", **local(repo))
    await decide_next(runtime_a, sid, "approved")
    started = await _shell_started(runtime_a, log, sid)

    await runtime_a.stop()          # the lifespan shutdown
    row = runtime_a.db.get_harness_session(sid)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")
    assert not _group_alive(started["pgid"])

    model_b = ScriptedModel([Reply(content="I will check the workspace first.")])
    runtime_b = runtimes(tmp_path, model_b, db=runtime_a.db)
    assert runtime_b.recover_after_restart() == []      # nothing was left running
    assert runtime_b.recover_after_restart() == []      # and it stays idempotent
    await runtime_b.resume(sid, **ADMIN)
    row = await wait_run_end(runtime_b, sid)
    assert row["status"] == "completed"

    shell, read = tool_turns(runtime_b, sid)
    assert shell["tool_call_id"] == "sh1"
    assert shell["content"].startswith(TEXT_RESTARTED_WHILE_RUNNING)
    assert "It was stopped when the backend stopped, with every process it started" in shell["content"]
    assert shell["meta"]["ok"] is None and shell["meta"]["stop_confirmed"] is True
    assert read["tool_call_id"] == "rd1"
    assert read["content"] == ("Not run: the session was interrupted "
                               "(interrupted_by_restart) before this tool started.")
    # The model saw both honest results.
    sent = [m for m in model_b.payloads[0]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in sent[-2:]] == ["sh1", "rd1"]


def _leftover(runtime, sid: str, *, pid: int, lstart: str | None) -> None:
    """What a dead backend left behind: a running session whose shell call
    started the process group `pid`."""
    db = runtime.db
    db.add_harness_turn(sid, "user", content="run it")
    owner = db.add_harness_turn(sid, "assistant", tool_calls=[
        {"id": "sh9", "name": "run_shell", "arguments": '{"command": "sleep 60"}'}])
    db.add_harness_event(sid, "tool_started", {
        "call_id": "sh9", "name": "run_shell", "assistant_step": owner["step_index"],
        "process_kind": "local", "pid": pid, "pgid": pid, "lstart": lstart,
        "process_started": True})
    assert db.start_harness_run(sid, ("idle",)) is not None


async def test_after_a_crash_recovery_kills_the_leftover_process_group(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="Checking what happened.")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    sid = view["id"]
    # The command's first process is still there with the recorded start
    # time, which is what shows the group is ours (it has a child too).
    leader = subprocess.Popen(["/bin/bash", "-c", "sleep 60 & echo $$; wait"],
                              stdout=subprocess.PIPE, start_new_session=True)
    pgid = int(leader.stdout.readline())
    lstart = read_process_start_time(pgid)
    # The leader is this test's child: it must be reaped the moment it dies,
    # or it stays a zombie and its group looks alive to the recovery.
    reaper = threading.Thread(target=leader.wait, daemon=True)
    reaper.start()
    try:
        assert _group_alive(pgid)
        _leftover(runtime, sid, pid=pgid, lstart=lstart)

        assert runtime.recover_after_restart() == [sid]
        row = runtime.db.get_harness_session(sid)
        assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")
        await wait_until(lambda: not _group_alive(pgid), timeout=10)
        (result,) = tool_turns(runtime, sid)
        assert result["content"].startswith(TEXT_RESTARTED_WHILE_RUNNING)
        assert f"A leftover process group {pgid} was still running and was killed." \
            in result["content"]
        assert runtime.recover_after_restart() == []
    finally:
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)
        reaper.join(10)


async def test_after_a_crash_a_group_whose_first_process_is_gone_is_left_alone_and_said_so(
        tmp_path, repo, runtimes):
    """Review round 5 (conf8, the workspace side decides; this is what the
    result says). The command's shell has exited and a child lives on
    under its id. After a restart that id may as well belong to a
    stranger, so nothing is killed, and the result says that something
    may still be running. (This test used to expect the kill.)"""
    model = ScriptedModel([Reply(content="Checking what happened.")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    sid = view["id"]
    leader = subprocess.Popen(["/bin/bash", "-c", "sleep 60 & echo $$; read _"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              start_new_session=True)
    pgid = int(leader.stdout.readline())
    lstart = read_process_start_time(pgid)
    leader.stdin.close()
    leader.wait(5)                  # the leader exits; its sleep lives on
    try:
        assert _group_alive(pgid)
        _leftover(runtime, sid, pid=pgid, lstart=lstart)

        assert runtime.recover_after_restart() == [sid]
        (result,) = tool_turns(runtime, sid)
        assert result["content"].startswith(TEXT_RESTARTED_WHILE_RUNNING)
        assert (f"Processes are still running under its process group id {pgid}"
                in result["content"])
        assert "nothing was killed" in result["content"]
        assert _group_alive(pgid)       # a stranger would have survived too
    finally:
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


# == approvals =============================================================================


async def test_an_approved_command_runs(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "touch made.txt"})]),
                           Reply(content="made it")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "make a file", **local(repo))
    card = await decide_next(runtime, sid, "approved")
    assert card["args"]["preview"]["command"] == "touch made.txt"
    assert card["run_goal"] == runtime.db.get_harness_session(sid)["title"]
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert (repo / "made.txt").exists()
    (result,) = tool_turns(runtime, sid)
    assert result["meta"]["approval"] == "approved" and result["meta"]["ok"] is True
    # A checkpoint was taken before the command, ahead of the approval.
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    assert checkpoint["kind"] == "auto"


async def test_a_denied_command_is_not_run_and_the_model_adapts(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "touch nope.txt"})]),
                           Reply(content="Understood, I will not create it.")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "make a file", **local(repo))
    await decide_next(runtime, sid, "denied")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert not (repo / "nope.txt").exists()
    (result,) = tool_turns(runtime, sid)
    assert result["content"].startswith("DENIED: shell_mutating. The action did not run.")
    assert result["meta"]["approval"] == "denied"
    assert model.payloads[1]["messages"][-1]["content"].startswith("DENIED")


async def test_an_unanswered_approval_expires_as_a_denial(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "touch late.txt"})]),
                           Reply(content="No answer; skipping it.")])
    runtime = runtimes(tmp_path, model, approval_timeout_seconds=0.5)
    sid = await start(runtime, "make a file", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert not (repo / "late.txt").exists()
    (result,) = tool_turns(runtime, sid)
    assert result["content"].startswith("No human decision within")
    assert "treated as denied" in result["content"]
    assert result["meta"]["approval"] == "expired"
    assert pending(runtime, sid) == []


# == fallback mode ===========================================================================


def _text_call(name: str, arguments: dict) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


async def test_fallback_mode_parses_text_calls_and_repairs_a_malformed_one(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(content="Let me look.\n<tool_call>{\"name\": \"read_file\", "
                      "\"arguments\": {path: README.md}</tool_call>"),
        Reply(content="Let me look again.\n" + _text_call("read_file", {"path": "README.md"})),
        Reply(content="The README says hello."),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "read the readme", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert row["tool_mode"] == "fallback" and row["tool_mode_reason"] == "requested"
    assert all("tools" not in p for p in model.payloads)
    assert model.payloads[0]["messages"][0]["content"].endswith(FALLBACK_PROTOCOL)

    repair = model.payloads[1]["messages"][-1]["content"]
    assert repair.startswith("Your tool call could not be parsed: invalid JSON")
    third = model.payloads[2]["messages"]
    assert third[-2]["role"] == "assistant"
    assert third[-2]["content"].startswith("Let me look again.\n<tool_call>")
    assert third[-1]["content"].startswith('<tool_result name="read_file"')
    assert "hello" in third[-1]["content"]
    (result,) = tool_turns(runtime, sid)
    assert result["meta"]["ok"] is True


async def test_fallback_repairs_stop_after_two_in_a_row(tmp_path, repo, runtimes):
    broken = "<tool_call>{\"name\": \"read_file\"</tool_call>"
    model = ScriptedModel([Reply(content=broken), Reply(content=broken),
                           Reply(content=broken)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    # Not "completed": the model wanted to act and nothing ran (Phase 130).
    assert (row["status"], row["status_reason"]) == ("paused", "tool_call_not_run")
    assert row["last_error"].startswith("The model's last 3 replies seem to hold a tool call")
    turns = turns_of(runtime, sid)
    repairs = [t for t in turns if t["meta"].get("synthetic") == "fallback_repair"]
    assert len(repairs) == 2
    assert len(model.payloads) == 3


TOOLS_REFUSED = ('"auto" tool choice requires --enable-auto-tool-choice and '
                 '--tool-call-parser to be set')


async def test_native_switches_to_fallback_when_the_server_refuses_tools_at_once(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(error=TOOLS_REFUSED, status=400),
                           Reply(content="Hello in fallback mode.")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    native_prompt = view["system_prompt"]
    await runtime.send_message(view["id"], "hi", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    assert row["status"] == "completed"
    assert row["tool_mode"] == "fallback"
    assert row["tool_mode_reason"].startswith("switched after the server refused native tools")
    assert row["prefix_epoch"] == 1
    assert row["system_prompt"].startswith(native_prompt)
    assert row["system_prompt"].endswith(FALLBACK_PROTOCOL)
    assert "tools" in model.payloads[0] and "tools" not in model.payloads[1]
    assert model.payloads[1]["messages"][0]["content"] == row["system_prompt"]
    assert log.of("tool_mode_switched", view["id"]) == [
        {"from": "native", "to": "fallback", "reason": row["tool_mode_reason"]}]


async def test_the_switch_never_happens_after_the_first_assistant_turn(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=TOOLS_REFUSED, status=400)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hi", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert row["tool_mode"] == "native" and row["prefix_epoch"] == 0
    assert "tool-call-parser" in row["last_error"]


# == budgets ================================================================================


async def test_a_token_budget_pauses_and_resume_can_raise_it(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})],
                                 usage={"prompt_tokens": 9000, "completion_tokens": 20}),
                           Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", token_budget=500, **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert row["tokens_used"] == 9020 and row["tokens_estimated"] is False
    assert len(model.payloads) == 1
    await runtime.resume(sid, token_budget=100_000, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert row["token_budget"] == 100_000


async def test_the_step_limit_pauses_a_run(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})])
                           for _ in range(3)])
    runtime = runtimes(tmp_path, model, max_steps_per_run=2)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "step_limit_reached")
    assert len(model.payloads) == 2


# == steering ================================================================================


async def test_messages_sent_mid_run_become_one_user_turn_at_the_next_boundary(
        tmp_path, repo, runtimes):
    gate = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", {"path": "README.md"})], wait_for=gate),
        Reply(content="Adjusted as you asked."),
    ])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "read the readme", **local(repo))
    await wait_until(lambda: model.payloads)
    first = await runtime.send_message(sid, "also check app.py", **ADMIN)
    second = await runtime.send_message(sid, "and be brief", **ADMIN)
    assert first["started"] is False and second["started"] is False
    assert [d["inbox_id"] for d in log.of("steer_queued", sid)] == \
        [first["inbox_id"], second["inbox_id"]]
    gate.set()
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    steer = [t for t in turns_of(runtime, sid)
             if t["role"] == "user" and t["meta"].get("inbox_ids")][-1]
    assert steer["content"] == "also check app.py\n\nand be brief"
    assert log.of("steer_consumed", sid)[-1] == {
        "inbox_ids": [first["inbox_id"], second["inbox_id"]],
        "step_index": steer["step_index"]}
    # It arrived after the tool result, in ONE message.
    messages = model.payloads[1]["messages"]
    assert messages[-2]["role"] == "tool"
    assert messages[-1]["content"].startswith("also check app.py\n\nand be brief")


# == fork ====================================================================================


async def test_a_fork_inside_a_tool_group_moves_to_the_boundary_and_shares_the_prefix(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", {"path": "a.txt"}, id="fa"),
                          call("read_file", {"path": "b.txt"}, id="fb")]),
        Reply(content="Read both."),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "read a and b", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    roles = [t["role"] for t in turns_of(runtime, sid)]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]

    forked = await runtime.fork(sid, 2, **ADMIN)     # step 2: inside the group
    assert forked["effective_step"] == 0
    fork_id = forked["session"]["id"]
    assert forked["session"]["parent_session_id"] == sid
    assert [t["role"] for t in forked["session"]["turns"]] == ["user"]
    assert (await runtime.fork(sid, 3, **ADMIN))["effective_step"] == 3

    model.push(Reply(content="Taking a different path."))
    await runtime.send_message(fork_id, "only read c instead", **ADMIN)
    assert (await wait_run_end(runtime, fork_id))["status"] == "completed"
    parent_first, fork_first = model.payloads[0], model.payloads[-1]
    assert fork_first["messages"][0] == parent_first["messages"][0]
    assert fork_first["tools"] == parent_first["tools"]
    assert fork_first["messages"][1]["content"].startswith(
        parent_first["messages"][1]["content"])
    assert "harness_session_fork" in [r["action"] for r in runtime.db.list_audit()]


# == rollback and workspace sharing ===============================================================


async def test_rollback_is_refused_while_a_session_sharing_the_workspace_runs(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(content="edited"),
    ])
    runtime = runtimes(tmp_path, model)
    editor = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(editor)
    assert "a - b" in (repo / "app.py").read_text()

    model.push(Reply(hang=True))
    other = await start(runtime, "long task", **local(repo))
    await asyncio.wait_for(model.hanging.wait(), 10)
    with pytest.raises(HarnessError) as refused:
        await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    assert refused.value.status == 409
    assert f"session {other} on the same workspace is running" in refused.value.message

    # The git_rollback TOOL is refused the same way.
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="could not roll back"))
    await runtime.send_message(editor, "undo it", **ADMIN)
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    tool = tool_turns(runtime, editor)[-1]
    assert tool["content"].startswith("Error: rollback refused: session")
    assert "a - b" in (repo / "app.py").read_text()

    await runtime.interrupt(other, **ADMIN)
    done = await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    assert done["performed"] is True and done["restored_files"] == ["app.py"]
    assert (repo / "app.py").read_text() == APP_PY
    # Every session sharing the workspace is told.
    for sid in (editor, other):
        assert runtime.db.pending_harness_inbox(sid) == 1
    kinds = {c["kind"] for c in runtime.db.list_harness_checkpoints(editor)}
    assert kinds == {"auto", "pre_rollback"}


# == spend ===================================================================================


async def test_spend_limit_refuses_launches_it_cannot_bound_or_has_reached(
        tmp_path, runtimes, orchestrator, db):
    spent = {"spend_usd": None, "spend_usd_upper": None, "complete": False, "launches": 1}
    launch = call("manifold_ops", {"op": "launch_gpu", "args": {
        "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}})
    model = ScriptedModel([Reply(tool_calls=[launch]), Reply(content="I cannot launch.")])
    runtime = runtimes(tmp_path, model, db=db, orchestrator=orchestrator,
                       spend_of_session=lambda sid: dict(spent))
    sid = await start(runtime, "launch a gpu", spend_limit_usd=10.0)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (refused,) = tool_turns(runtime, sid)
    assert "its spend cannot be bounded" in refused["content"]
    assert db.list_launches() == []

    # A known upper bound at the limit pauses the session before any call.
    spent.update({"spend_usd": 10.0, "spend_usd_upper": 12.0, "complete": True})
    calls_before = len(model.payloads)
    await runtime.send_message(sid, "try again", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "spend_limit_reached")
    assert len(model.payloads) == calls_before
    model.push(Reply(content="ok, carrying on"))
    await runtime.resume(sid, spend_limit_usd=100.0, **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"


async def test_a_launch_goes_through_request_launch_after_gpu_spend_approval(
        tmp_path, runtimes, orchestrator, db):
    launch = call("manifold_ops", {"op": "launch_gpu", "args": {
        "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}})
    model = ScriptedModel([Reply(tool_calls=[launch]), Reply(content="Launched.")])
    runtime = runtimes(tmp_path, model, db=db, orchestrator=orchestrator)
    sid = await start(runtime, "launch a gpu")
    card = await decide_next(runtime, sid, "approved")
    assert card["action"] == "gpu_spend"
    assert card["args"]["preview"]["hourly_rate_usd"] == 1.29
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (launched,) = db.list_launches()
    assert launched["purpose"] == f"harness:{sid} agent session"
    assert launched["created_by"] == "root-admin"
    view = runtime.get(sid, role="admin")
    assert view["spend_counts"] == "instances launched by this session"
    assert view["spend_launches"] == 1


# == context accounting and model errors =========================================================


async def test_a_silently_truncated_prompt_is_detected_on_a_default_window(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})],
                                 usage={"prompt_tokens": 50, "completion_tokens": 5})])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    assert view["context_window"] is None
    assert view["context_window_source"] == "config_default"
    await runtime.send_message(view["id"], "go", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    (suspected,) = log.of("context_truncation_suspected", view["id"])
    assert suspected["reported"] == 50 and suspected["estimated"] > 100
    assert row["context_window"] == 50
    assert row["context_window_source"] == "observed_truncation"
    compaction = next(t for t in turns_of(runtime, view["id"]) if t["role"] == "compaction")
    assert compaction["meta"]["trigger"] == "observed_truncation"
    # A 50-token window cannot hold even the system prompt: an honest pause.
    assert (row["status"], row["status_reason"]) == ("paused", "context_exhausted")


async def test_a_retry_after_error_is_retried_with_backoff(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(error="model is loading", status=503),
                           Reply(content="ready now")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert 5.0 in runtime._sleep.calls
    (retry,) = log.of("model_retry", sid)
    assert retry["attempt"] == 1 and retry["wait_seconds"] == 5.0


async def test_a_busy_server_is_asked_for_ten_minutes(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(error="overloaded", status=503) for _ in range(40)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hello", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed" and "overloaded" in row["last_error"]
    waits = [s for s in runtime._sleep.calls if s >= 5]
    assert waits[:5] == [5.0, 10.0, 20.0, 30.0, 30.0]
    assert 600 <= sum(waits) < 630
    assert f"asked again {len(waits)} times" in row["last_error"]


OVERFLOW = ("This model's maximum context length is 4096 tokens. However, you requested "
            "9000 tokens (8000 in the messages, 1000 in the completion).")


async def test_a_context_overflow_compacts_and_retries_once(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(content="fits now")])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    compaction = next(t for t in turns_of(runtime, sid) if t["role"] == "compaction")
    assert compaction["meta"]["trigger"] == "context_length_exceeded"
    assert model.payloads[-1]["messages"][1]["content"].startswith("<compaction_summary")


async def test_an_overflow_that_survives_compaction_pauses(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(error=OVERFLOW, status=400)])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "context_exhausted")


async def test_a_cut_stream_fails_the_session_honestly(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="partial", cut=True) for _ in range(9)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert "closed the stream" in row["last_error"]
    assert len(model.payloads) == 4         # each of them is paid for


# == creation checks, visibility, model info ======================================================


async def test_local_sessions_need_an_admin_a_token_and_no_mock_mode(tmp_path, repo, runtimes):
    model = ScriptedModel()
    runtime = runtimes(tmp_path, model)
    with pytest.raises(HarnessError) as operator:
        await runtime.create_session({"model": "m", **local(repo)}, principal="op1",
                                     role="operator")
    assert operator.value.status == 403
    for refuse in (runtimes(tmp_path / "mock", model, mock_mode=True),
                   runtimes(tmp_path / "open", model, api_token="")):
        with pytest.raises(HarnessError) as refused:
            await refuse.create_session({"model": "m", **local(repo)}, **ADMIN)
        assert refused.value.status == 409
    outside = tmp_path.parent
    with pytest.raises(HarnessError) as not_listed:
        await runtime.create_session({"model": "m", "workspace_kind": "local",
                                      "workspace_root": str(outside)}, **ADMIN)
    assert not_listed.value.status == 409
    with pytest.raises(HarnessError) as unknown_class:
        await runtime.create_session({"model": "m", "gated_classes": ["nope"]}, **ADMIN)
    assert unknown_class.value.status == 422
    with pytest.raises(HarnessError) as remote:
        await runtime.create_session({"model": "m", "workspace_kind": "remote_gpu"}, **ADMIN)
    assert remote.value.status == 422
    with pytest.raises(HarnessError) as not_connected:
        await runtime.create_session({"model": "m", "workspace_kind": "remote_gpu",
                                      "instance_id": "i-gone"}, **ADMIN)
    assert not_connected.value.status == 409


async def test_an_unroutable_model_is_a_409_with_the_gateways_words(tmp_path, runtimes):
    gateway = FakeGateway(ScriptedModel())
    gateway.plan_errors.append(RouteError(404, "The model 'ghost' does not exist.",
                                          "model_not_found"))
    runtime = runtimes(tmp_path, gateway=gateway)
    with pytest.raises(HarnessError) as refused:
        await runtime.create_session({"model": "ghost"}, **ADMIN)
    assert refused.value.status == 409 and "does not exist" in refused.value.message


async def test_visibility_and_control(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="hi")])
    runtime = runtimes(tmp_path, model)
    local_view = await runtime.create_session({"model": "m", **local(repo)}, **ADMIN)
    mine = await runtime.create_session({"model": "m"}, principal="op1", role="operator")
    with pytest.raises(HarnessError) as hidden:
        runtime.get(local_view["id"], role="operator")
    assert hidden.value.status == 404
    assert [s["id"] for s in runtime.list(role="operator")] == [mine["id"]]
    assert {s["id"] for s in runtime.list(role="admin")} == {mine["id"], local_view["id"]}
    with pytest.raises(HarnessError) as control:
        await runtime.send_message(local_view["id"], "x", principal="op1", role="operator")
    assert control.value.status == 403
    with pytest.raises(HarnessError) as other:
        await runtime.send_message(mine["id"], "x", principal="op2", role="operator")
    assert other.value.status == 403 and "belongs to op1" in other.value.message
    sent = await runtime.send_message(mine["id"], "hello", principal="op1", role="operator")
    assert sent["started"] is True
    assert (await wait_run_end(runtime, mine["id"]))["status"] == "completed"
    assert runtime.get(mine["id"], role="viewer")["status"] == "completed"


async def test_model_info_takes_the_servers_window_and_the_probe_verdict(tmp_path, runtimes):
    class Dispatcher:
        async def model_ready(self, instance_id, task_id, port, *, agent_probe=False):
            assert agent_probe is False
            return {"ready": True, "agent_probe": "done", "tool_calling_verified": False}

        def touch_activity(self, instance_id):
            pass

    model = ScriptedModel(max_model_len=32768)
    runtime = runtimes(tmp_path, model, dispatcher=Dispatcher())
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    assert (view["context_window"], view["context_window_source"]) == (32768, "server")
    assert (view["tool_mode"], view["tool_mode_reason"]) == ("fallback",
                                                             "agent probe: no tool calls")
    capped = await runtime.create_session({"model": "m", "context_window": 8192,
                                           "tool_mode": "native"}, **ADMIN)
    assert (capped["context_window"], capped["context_window_source"]) == (8192, "request")
    assert (capped["tool_mode"], capped["tool_mode_reason"]) == ("native", "requested")
    plain = runtimes(tmp_path / "plain", ScriptedModel())
    unknown = await plain.create_session({"model": "m"}, **ADMIN)
    assert unknown["context_window"] is None
    assert unknown["context_window_source"] == "config_default"
    assert unknown["tool_mode_reason"] == "assumed: OpenAI-compatible engine"


async def test_pinned_files_are_read_through_the_jail(tmp_path, repo, runtimes):
    (repo / "AGENTS.md").write_text("Always run the tests.\n")
    secret = tmp_path / "outside-secret.md"
    secret.write_text("TOP SECRET\n")
    os.symlink(secret, repo / "CLAUDE.md")
    runtime = runtimes(tmp_path, ScriptedModel())
    view = await runtime.create_session({"model": "m", **local(repo)}, **ADMIN)
    prompt = view["system_prompt"]
    assert "### AGENTS.md\nAlways run the tests." in prompt
    assert "TOP SECRET" not in prompt
    assert "(CLAUDE.md was not loaded:" in prompt


# == MCP tools ================================================================================


async def test_mcp_tools_ask_unless_auto_approved(tmp_path, runtimes):
    from tests.test_harness_mcp_client import make_fake_server, make_manager

    manager, _ = make_manager({"fake": {"command": "fake-mcp", "operators": True,
                                        "auto_approve": ["read_thing"]}},
                              {"fake": make_fake_server})
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "x"})]),
        Reply(tool_calls=[call("mcp__fake__boom", {})]),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "m", "mcp_servers": ["fake"]},
                                            principal="op1", role="operator")
        sid = view["id"]
        assert "mcp__fake__read_thing" in view["tool_names"]
        await runtime.send_message(sid, "use the tools", principal="op1", role="operator")
        card = await decide_next(runtime, sid, "approved")
        assert card["action"] == "external_mcp_write"
        assert card["args"]["server"] == "fake"
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
        read, boom = tool_turns(runtime, sid)
        assert read["content"] == "read x" and "approval" not in read["meta"]
        assert boom["meta"]["approval"] == "approved" and boom["meta"]["ok"] is False
        audits = [json.loads(r["detail"]) for r in runtime.db.list_audit()
                  if r["action"] == "harness_mcp_call"]
        assert {a["approval"] for a in audits} == {"auto_approve", "approved"}
    finally:
        await manager.close()


# == more interrupt shapes ====================================================================


async def test_an_interrupt_during_an_approval_wait_expires_the_card(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "touch x.txt"})])])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    (card,) = await wait_until(lambda: pending(runtime, sid))
    assert runtime.db.get_harness_session(sid)["status"] == "waiting_approval"
    result = await runtime.interrupt(sid, **ADMIN)
    assert result["status"] == "paused"
    assert runtime.db.get_approval(card["id"])["status"] == "expired"
    (tool,) = tool_turns(runtime, sid)
    assert tool["content"] == ("Not run: the session was interrupted (interrupted_by_user) "
                               "before this tool started.")
    assert tool["meta"]["ok"] is False and tool["meta"]["started"] is False
    assert not (repo / "x.txt").exists()


class DelayedReadAdapter(LocalWorkspaceAdapter):
    def __init__(self, root, delays, done):
        super().__init__(root)
        self.delays = delays
        self.done = done

    async def read_bytes(self, path, *, max_bytes):
        await asyncio.sleep(self.delays.get(os.path.basename(path), 0))
        data = await super().read_bytes(path, max_bytes=max_bytes)
        self.done.append(os.path.basename(path))
        return data


async def test_an_interrupted_parallel_group_keeps_finished_results_in_call_order(
        tmp_path, repo, runtimes):
    done: list = []
    model = ScriptedModel([Reply(tool_calls=[
        call("read_file", {"path": "a.txt"}, id="pa"),
        call("read_file", {"path": "b.txt"}, id="pb"),
        call("read_file", {"path": "c.txt"}, id="pc")])])
    runtime = runtimes(tmp_path, model, adapter_factory=lambda s: DelayedReadAdapter(
        s["workspace_root"], {"b.txt": 30}, done))
    sid = await start(runtime, "read three", **local(repo))
    await wait_until(lambda: {"a.txt", "c.txt"} <= set(done))
    await runtime.interrupt(sid, **ADMIN)
    a, b, c = tool_turns(runtime, sid)
    assert [t["tool_call_id"] for t in (a, b, c)] == ["pa", "pb", "pc"]
    assert a["meta"]["ok"] is True and "alpha" in a["content"]
    assert c["meta"]["ok"] is True and "charlie" in c["content"]
    assert b["meta"]["synthetic"] == "interrupted_by_user" and b["meta"]["ok"] is None
    assert b["content"] == ("Interrupted by the user while running. A stop was requested "
                            "but whether it stopped is unknown.")


async def test_an_interrupted_mcp_call_says_it_may_still_complete(tmp_path, runtimes):
    from tests.test_harness_mcp_client import make_fake_server, make_manager

    manager, _ = make_manager({"fake": {"command": "fake-mcp", "auto_approve": ["slow"]}},
                              {"fake": make_fake_server})
    model = ScriptedModel([Reply(tool_calls=[call("mcp__fake__slow", {"seconds": 30})])])
    runtime = runtimes(tmp_path, model, mcp=manager)
    log = EventLog(runtime.db)
    try:
        sid = await start(runtime, "be slow", mcp_servers=["fake"])
        await wait_until(lambda: log.of("tool_started", sid))
        await asyncio.sleep(0.3)        # let the request reach the server
        await runtime.interrupt(sid, **ADMIN)
        (tool,) = tool_turns(runtime, sid)
        assert tool["content"].startswith("Interrupted by the user while running. Manifold "
                                          "stopped waiting for the answer")
        assert "may still complete there" in tool["content"]
        assert tool["meta"]["ok"] is None
    finally:
        await manager.close()


async def test_a_remote_command_is_stopped_on_the_instance_when_interrupted(
        tmp_path, monkeypatch, runtimes):
    from tests.harness_support import LocalBashConnection

    isolate_home(monkeypatch, tmp_path)
    root = make_git_repo(tmp_path / "remote-root", {"README.md": "remote\n"})
    conn = LocalBashConnection(tmp_path / "remote-side")
    touched: list = []

    class Dispatcher:
        def touch_activity(self, instance_id):
            touched.append(instance_id)

    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "sleep 30"})])])
    runtime = runtimes(tmp_path, model, connection_for=lambda iid: conn,
                       remote_allowed_roots=(os.path.realpath(tmp_path),),
                       dispatcher=Dispatcher())
    log = EventLog(runtime.db)
    view = await runtime.create_session({
        "model": "scripted", "workspace_kind": "remote_gpu", "instance_id": "i-remote",
        "workspace_root": os.path.realpath(root)}, principal="op1", role="operator")
    assert (view["sandbox"], view["instance_id"]) == ("remote", "i-remote")
    assert "git_status" in view["tool_names"]
    sid = view["id"]
    await runtime.send_message(sid, "wait on the box", principal="op1", role="operator")
    card = await decide_next(runtime, sid, "approved")      # remote: mutating is gated
    assert card["action"] == "shell_mutating"
    started = await _shell_started(runtime, log, sid)
    assert started["process_kind"] == "remote" and started["pidfile"]
    # on_start fires when the channel opens; the remote shell writes the
    # pidfile a moment later. Before that a stop could not be confirmed.
    pidfile = Path(started["pidfile"].replace("$HOME", str(conn.home)))
    # Since round 12 the command proves it started after the login profile
    # by emptying <pidfile>.start; an interrupt before that cannot say
    # whether it ran (round 14). Wait until the command itself is running.
    start_mark = pidfile.with_name(pidfile.name + ".start")
    await wait_until(lambda: pidfile.exists() and start_mark.exists()
                     and start_mark.stat().st_size == 0)
    await runtime.interrupt(sid, principal="op1", role="operator")
    (tool,) = tool_turns(runtime, sid)
    assert tool["meta"]["stop_confirmed"] is True and tool["meta"]["ok"] is False
    assert "it was stopped on the instance, with every process in its login shell" in tool["content"]
    assert "i-remote" in touched


# == sandbox choice ===========================================================================


async def test_docker_is_used_when_usable_and_required_when_configured(
        tmp_path, repo, runtimes):
    from app.harness.workspace import DockerProbe
    from tests.harness_support import FakeDockerExecutor

    async def usable():
        return DockerProbe(True, "/usr/local/bin/docker", None)

    async def missing():
        return DockerProbe(False, None, "docker is not installed")

    def factory(session):
        return LocalWorkspaceAdapter(session["workspace_root"],
                                     executor_for_shell=FakeDockerExecutor(
                                         session["workspace_root"]))

    auto = runtimes(tmp_path, ScriptedModel(), local_sandbox="auto", docker_probe=usable,
                    adapter_factory=factory)
    view = await auto.create_session({"model": "m", **local(repo)}, **ADMIN)
    assert view["sandbox"] == "docker"
    assert "Shell commands run in a container (image python:3.12-slim)" in view["system_prompt"]
    assert ".git directory is read-only inside the container" in view["system_prompt"]
    roots = (str(tmp_path),)
    host = runtimes(tmp_path / "h", ScriptedModel(), local_sandbox="auto", docker_probe=missing,
                    local_roots=roots)
    assert (await host.create_session({"model": "m", **local(repo)}, **ADMIN))["sandbox"] == "host"
    strict = runtimes(tmp_path / "s", ScriptedModel(), local_sandbox="docker",
                      docker_probe=missing, local_roots=roots)
    with pytest.raises(HarnessError) as refused:
        await strict.create_session({"model": "m", **local(repo)}, **ADMIN)
    assert refused.value.status == 409 and "docker is not installed" in refused.value.message


# == fork with rollback, resume refusals, the view ============================================


async def test_a_fork_with_rollback_restores_the_workspace_as_it_was_after_that_step(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(content="edited"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert "a - b" in (repo / "app.py").read_text()
    with pytest.raises(HarnessError) as nothing:
        await runtime.resume(sid, **ADMIN)
    assert nothing.value.status == 409 and "nothing to resume" in nothing.value.message

    later = await runtime.fork(sid, 3, rollback=True, **ADMIN)
    assert later["rollback"]["performed"] is False
    assert "a - b" in (repo / "app.py").read_text()

    early = await runtime.fork(sid, 0, rollback=True, **ADMIN)
    assert early["effective_step"] == 0
    assert early["rollback"]["performed"] is True
    assert early["rollback"]["restored_files"] == ["app.py"]
    assert (repo / "app.py").read_text() == APP_PY
    fork_checkpoints = runtime.db.list_harness_checkpoints(early["session"]["id"])
    assert [c["kind"] for c in fork_checkpoints] == ["pre_rollback"]


async def test_the_view_reports_context_and_cache_figures_only_when_known(
        tmp_path, repo, runtimes):
    def with_cache(payload):
        return Reply(content="cached", usage={
            "prompt_tokens": estimate_tokens(payload), "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 1234}})

    model = ScriptedModel([with_cache])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hi", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    view = runtime.get(sid, role="admin")
    assert view["cache"]["last_cached_tokens"] == 1234
    assert view["cache"]["last_prompt_tokens"] == estimate_tokens(model.payloads[0])
    assert view["context"]["exact"] is True
    assert view["context"]["window"] is None and view["context"]["percent"] is None
    assert view["context"]["window_source"] == "config_default"
    assert view["context"]["effective_window"] == 32768
    assert "tools_json" not in view and "read_file" in view["tool_names"]
    assert view["tokens_estimated"] is False


async def test_shell_output_streams_as_tool_output_deltas(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "echo hello-shell"},
                                                  id="sh")]),
                           Reply(content="it said hello")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "say hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    deltas = log.of("tool_output_delta", sid)
    assert deltas and all(d["call_id"] == "sh" for d in deltas)
    assert "hello-shell" in "".join(d["text"] for d in deltas)
    (tool,) = tool_turns(runtime, sid)
    assert tool["content"] == "exit 0\nhello-shell" and tool["meta"]["risk"] == "read_only"
    assert pending(runtime, sid) == []


# == restart seams ============================================================================


async def test_kill_leftover_reports_what_it_found_for_each_kind(tmp_path, runtimes):
    reaped: list = []
    killed: list = []

    def fake_reap(*, pid, pgid, start_time):
        reaped.append((pid, pgid, start_time))
        return {111: "killed", 222: "pid_reused", 333: "unknown"}[pid]

    def fake_docker_kill(name):
        killed.append(name)
        return f"Its sandbox container {name} was still running and was killed."

    runtime = runtimes(tmp_path, ScriptedModel(), reap_leftover=fake_reap,
                       docker_kill=fake_docker_kill)
    kill = runtime.store.kill_leftover
    assert kill({"process_kind": "local", "pid": 111, "pgid": 111, "lstart": "Thu"}) == \
        "A leftover process group 111 was still running and was killed."
    assert "now belongs to a different process, so nothing was killed" in kill(
        {"process_kind": "local", "pid": 222, "pgid": 222, "lstart": "Fri"})
    assert "its start time was not recorded" in kill(
        {"process_kind": "local", "pid": 333, "pgid": 333})
    both = kill({"process_kind": "docker", "pid": 111, "pgid": 111, "lstart": "Thu",
                 "container": "manifold-hx-abcd1234"})
    assert both.startswith("Its sandbox container manifold-hx-abcd1234 was still running")
    assert killed == ["manifold-hx-abcd1234"]
    # A remote process cannot be reached at startup: nothing is claimed.
    assert kill({"process_kind": "remote", "pidfile": "$HOME/x.pid"}) is None
    assert reaped[-1] == (111, 111, "Thu")


async def test_a_stale_running_row_can_still_be_interrupted(tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel())
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    assert runtime.db.start_harness_run(view["id"], ("idle",)) is not None
    assert not runtime.is_running(view["id"])          # no task owns it here
    result = await runtime.interrupt(view["id"], **ADMIN)
    assert (result["status"], result["reason"]) == ("paused", "interrupted_by_user")


async def test_nothing_new_starts_after_stop(tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel())
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    await runtime.stop()
    for attempt in (runtime.send_message(view["id"], "hi", **ADMIN),
                    runtime.create_session({"model": "m"}, **ADMIN)):
        with pytest.raises(HarnessError) as refused:
            await attempt
        assert refused.value.status == 503


async def test_approval_rules_for_the_routes(tmp_path, repo, runtimes):
    from tests.test_harness_mcp_client import make_fake_server, make_manager

    manager, _ = make_manager({"open": {"command": "x", "operators": True},
                               "closed": {"command": "y"}},
                              {"open": make_fake_server, "closed": make_fake_server})
    runtime = runtimes(tmp_path, ScriptedModel(), mcp=manager)
    try:
        local_view = await runtime.create_session({"model": "m", **local(repo)}, **ADMIN)
        none_view = await runtime.create_session({"model": "m"}, principal="op1",
                                                 role="operator")
        local_card = {"run_id": f"harness:{local_view['id']}", "action": "shell_mutating",
                      "args": {}}
        shell_card = {"run_id": f"harness:{none_view['id']}", "action": "gpu_spend",
                      "args": {}}
        open_mcp = {"run_id": f"harness:{none_view['id']}", "action": "external_mcp_write",
                    "args": {"server": "open"}}
        closed_mcp = {**open_mcp, "args": {"server": "closed"}}
        autopilot = {"run_id": "0123456789ab", "action": "launch", "args": {}}
        assert runtime.approval_needs_admin(local_card) is True
        assert runtime.approval_needs_admin(shell_card) is False
        assert runtime.approval_needs_admin(open_mcp) is False
        assert runtime.approval_needs_admin(closed_mcp) is True
        assert runtime.approval_needs_admin(autopilot) is False
        assert runtime.approval_visible(local_card, role="operator") is False
        assert runtime.approval_visible(local_card, role="admin") is True
        assert runtime.approval_visible(shell_card, role="viewer") is True
        with pytest.raises(HarnessError) as hidden:
            runtime.visible_session(local_view["id"], role="operator")
        assert hidden.value.status == 404
        with pytest.raises(HarnessError) as admin_only:
            await runtime.create_session({"model": "m", "mcp_servers": ["closed"]},
                                         principal="op1", role="operator")
        assert admin_only.value.status == 403
    finally:
        await manager.close()
