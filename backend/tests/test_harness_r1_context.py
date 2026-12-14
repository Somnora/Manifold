"""Phase 119 review round 1: context-engine and store fixes.

conf10  Compaction must never summarize away what the model is about to
        answer (the newest user instruction, steering, a tool group and its
        results), whatever the token budget; the kept tail is sized with a
        realistic summary reservation, not the summarizer's whole max_tokens;
        and the mechanical fallback digest says so whenever it cuts a user
        message.
conf12  A spilled output made of long lines must be readable to its last
        character by following the read_file pointer and read_file's own
        "read more" notices; the pointer must say how the saved copy is laid
        out and what read_file cannot reach.
conf20  Approval cards expired by restart recovery get the same
        harness_approval_expired audit row the approval gate writes.

No network, no model server, no Docker: a ScriptedModel plays the model and
every database is a temp SQLite file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.config import HarnessSettings
from app.db import Database
from app.harness import context_engine as ce
from app.harness.persistence import RESTART_CAUSE, HarnessStore, new_session_id
from app.harness.tools import ToolRegistry
from app.harness.tools import files as file_tools
from app.harness.workspace import NullWorkspace, scratch_dir_for, write_spill
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
    wait_run_end,
)

ADMIN = {"principal": "root-admin", "role": "admin"}

# The instruction from the finding: a pasted log, then the request, then the
# constraint at the very end, where a 300-character cut never reaches.
INSTRUCTION = ("Here is the failing log:\n" + "".join(
    f"2026-12-11T10:00:{i % 60:02d} WARN worker[{i}] retry budget exhausted\n"
    for i in range(250)) + "Fix the retry bug in mod1.py. "
    "FINAL-REQUIREMENT: never touch config.yaml.")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class Turns:
    """Turn rows shaped like HarnessStore returns them."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, role: str, content: str | None = None, **fields) -> dict:
        row = {"id": len(self.rows) + 1, "session_id": "hs_r1", "role": role,
               "step_index": len(self.rows), "content": content,
               "reasoning_content": None, "tool_calls": None,
               "tool_call_id": None, "tool_name": None, "usage": None,
               "cached_tokens": None, "meta": {}}
        row.update(fields)
        self.rows.append(row)
        return row

    def tool_group(self, prefix: str, n: int, size: int = 400) -> None:
        calls = [{"id": f"{prefix}{i}", "name": "read_file",
                  "arguments": json.dumps({"path": f"{prefix}{i}.py"})}
                 for i in range(n)]
        self.add("assistant", f"reading {prefix}", tool_calls=calls)
        for c in calls:
            self.add("tool", "r" * size, tool_call_id=c["id"],
                     tool_name="read_file", meta={"ok": True})


def history(n_groups: int = 6) -> Turns:
    t = Turns()
    t.add("user", "start the work")
    for k in range(n_groups):
        t.tool_group(f"g{k}_", 2)
    return t


def steps(rows) -> list[int]:
    return [row["step_index"] for row in rows]


@pytest.fixture
def repo_factory(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)

    def make(files: dict[str, str]) -> Path:
        return make_git_repo(tmp_path / "repo", files)
    return make


# ---------------------------------------------------------------------------
# conf10: plan_compaction always keeps what the model is about to answer
# ---------------------------------------------------------------------------


def test_a_pending_user_message_is_kept_even_with_a_zero_token_budget():
    t = history()
    t.add("assistant", "All done with the first request.")
    instruction = t.add("user", INSTRUCTION)
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=8,
                                            max_tail_tokens=0)
    assert kept == [instruction]
    assert to_summarize == t.rows[:-1]


def test_every_message_after_the_last_reply_is_kept_steering_included():
    t = history()
    t.add("assistant", "Finished.")
    first = t.add("user", "Now refactor the parser.")
    steer = t.add("user", "Also: never touch config.yaml.")
    _, kept = ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=0)
    assert kept == [first, steer]


def test_a_tool_group_with_steering_after_it_is_kept_whole():
    t = history()
    t.tool_group("last_", 3)
    t.add("user", "Stop after this group and report.")
    group_start = len(t.rows) - 5             # assistant + 3 results + steer
    # keep_recent=1 alone would start the tail at the steering message and
    # summarize the results the model is about to read.
    _, kept = ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=0)
    assert steps(kept) == steps(t.rows[group_start:])
    assert kept[0]["role"] == "assistant" and kept[0]["tool_calls"]


def test_an_interrupted_reply_is_kept_with_the_note_that_continues_it():
    t = history()
    reply = t.add("assistant", "Half of an answ", meta={"interrupted": True})
    note = t.add("user", "[Your previous reply was interrupted. Continue from "
                 "where you stopped.]", meta={"synthetic": "resume_note"})
    _, kept = ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=0)
    assert kept == [reply, note]


def test_a_repair_note_is_kept_with_the_reply_it_is_about():
    t = history()
    reply = t.add("assistant", '<tool_call>{"name": "read_file"')
    note = t.add("user", "Your tool call could not be parsed: never closed.",
                 meta={"synthetic": "fallback_repair"})
    _, kept = ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=0)
    assert kept == [reply, note]


def test_nothing_pending_may_still_empty_the_tail():
    # The newest turn is a final answer: nothing is waiting for a reply, so
    # the token bound alone decides (a compaction there is rare, but legal).
    t = history()
    t.add("assistant", "Finished.")
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=4,
                                            max_tail_tokens=0)
    assert kept == [] and to_summarize == t.rows


def test_only_the_pending_message_after_a_summary_means_nothing_to_do():
    t = Turns()
    t.add("compaction", '<compaction_summary covers_steps="0-9">\nx\n'
          "</compaction_summary>", meta={"covers_from_step": 0})
    t.add("user", INSTRUCTION)
    # Summarizing again would shrink nothing and lose the instruction: the
    # runtime then pauses with context_exhausted if it does not fit.
    assert ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=0) is None


def test_the_pending_group_is_kept_on_top_of_the_budget_not_instead_of_it():
    t = history(n_groups=4)
    t.add("assistant", "Finished.")
    t.add("user", "next")

    def estimate(turn):
        return len(turn.get("content") or "")

    # keep_recent asks for 8 turns; the budget has room for the last tool
    # group and what follows it, not for the group before. The budget still
    # shrinks the tail as before; the floor only stops it at the pending
    # message.
    budget = estimate(t.rows[-1]) + estimate(t.rows[-2]) + 3 * 400 + 20
    _, kept = ce.plan_compaction(t.rows, keep_recent=8, max_tail_tokens=budget,
                                 estimate=estimate)
    assert [turn["content"] for turn in kept] == [
        "reading g3_", "r" * 400, "r" * 400, "Finished.", "next"]
    assert sum(estimate(turn) for turn in kept) <= budget


# ---------------------------------------------------------------------------
# conf10: the kept tail's budget reserves a realistic summary
# ---------------------------------------------------------------------------


def test_tail_budget_is_not_zeroed_by_the_summarizers_whole_max_tokens():
    session = {"system_prompt": "s" * 7000, "tools_json": "[]",
               "tool_mode": "native"}
    system = ce.estimate_tokens_text(session["system_prompt"])
    # Before the fix: 0.5 * 16384 - system - 8192 = 0 for ANY system prompt.
    budget = ce.tail_token_budget(session, 16384, summary_tokens=8192)
    assert budget == 8192 - system - 16384 // 8
    assert budget > 0
    # A smaller call cap is still the bound when it is the smaller one.
    assert ce.tail_token_budget(session, 16384, summary_tokens=500) == \
        8192 - system - 500
    # Big windows keep the full reservation.
    assert ce.tail_token_budget(session, 131072, summary_tokens=8192) == \
        65536 - system - 8192


# ---------------------------------------------------------------------------
# conf10: the fallback digest never cuts a user message silently
# ---------------------------------------------------------------------------


def test_the_fallback_digest_says_when_it_cuts_a_user_message():
    t = Turns()
    older = "Please refactor the parser. " + "detail " * 200 + "OLDER-END"
    newest = ("Refactor the parser. " + "Keep the public API stable. " * 60
              + "FINAL-REQUIREMENT: never touch config.yaml.")
    assert 300 < len(newest) < 4000
    t.add("user", older)
    t.add("assistant", "ok")
    t.add("user", newest)
    t.add("assistant", "Working on it.")
    digest = ce.fallback_summary(t.rows)
    lines = digest.split("\n")
    older_line = next(line for line in lines if line.startswith("- [step 0]"))
    newest_line = next(line for line in lines if line.startswith("- [step 2]"))
    # The older message is cut to its head and tail, and the cut is stated
    # with its size.
    flat_older = " ".join(older.split())
    head, tail = 150, 150                          # the 300-character cap, halved
    assert older_line == (
        f"- [step 0] {flat_older[:head]} [... {len(flat_older) - head - tail} "
        "characters of this message are not in this digest ...] "
        f"{flat_older[-tail:]}")
    assert older_line.endswith("OLDER-END")        # the tail is kept
    # The newest user message in the range is kept whole when it fits the
    # larger cap; its last requirement is there.
    assert newest_line == "- [step 2] " + " ".join(newest.split())
    assert "FINAL-REQUIREMENT: never touch config.yaml." in newest_line


def test_a_very_long_newest_message_keeps_its_head_and_tail_and_says_so():
    t = Turns()
    huge = "BEGIN " + "pasted " * 3000 + "FINAL-REQUIREMENT: keep it."
    t.add("user", huge)
    t.add("assistant", "Working.")
    line = next(line for line in ce.fallback_summary(t.rows).split("\n")
                if line.startswith("- [step 0]"))
    assert line.startswith("- [step 0] BEGIN pasted")
    assert line.endswith("FINAL-REQUIREMENT: keep it.")
    assert "characters of this message are not in this digest" in line
    assert len(line) < 4200


# ---------------------------------------------------------------------------
# conf10 end to end: the runtime, default settings, the instruction arrives
# as compaction fires
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned-22KB", "no-pinned"])
@pytest.mark.parametrize("summary_fails", [True, False], ids=["fallback", "model"])
async def test_the_pending_instruction_reaches_the_request_after_compaction(
        tmp_path, repo_factory, pinned, summary_fails):
    files = {"mod1.py": "x = 1\n" * 2000}
    if pinned:
        files["AGENTS.md"] = "rule line\n" * 2200       # 22 KB, under the cap
    repo = repo_factory(files)
    model = ScriptedModel(summaries=[Reply(error="summarizer exploded", status=500)]
                          if summary_fails else [])
    runtime = build_runtime(tmp_path, model)             # default HarnessSettings
    try:
        model.push(Reply(tool_calls=[call("read_file", {"path": "mod1.py"})]),
                   Reply(content="Read it."))
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local",
             "workspace_root": str(repo)}, **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "read mod1.py", **ADMIN)
        assert (await wait_run_end(runtime, sid))["status"] == "completed"

        # Shrink the window so the instruction itself crosses the threshold:
        # compaction fires before the call that must answer it.
        session = runtime.db.get_harness_session(sid)
        tokens, _ = runtime._context(session, runtime.db.list_harness_turns(sid))
        need = tokens + ce.estimate_tokens_text(INSTRUCTION)
        runtime.db.update_harness_session(sid, context_window=int(need / 0.78 * 0.97))
        model.push(Reply(content="Done."))
        await runtime.send_message(sid, INSTRUCTION, **ADMIN)
        row = await wait_run_end(runtime, sid)

        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        turns = runtime.db.list_harness_turns(sid)
        compactions = [turn for turn in turns if turn["role"] == "compaction"]
        assert len(compactions) == 1
        assert compactions[0]["meta"]["summary_source"] == (
            "fallback" if summary_fails else "model")
        # The instruction was copied after the summary, word for word.
        copies = [turn for turn in turns if "copied_from_step" in turn["meta"]]
        assert INSTRUCTION in [turn["content"] for turn in copies]
        # And the model's next request carries all of it.
        sent = "\n".join(str(m.get("content")) for m in model.payloads[-1]["messages"])
        assert model.payloads[-1]["messages"][1]["content"].startswith("<compaction_summary")
        assert INSTRUCTION in sent
    finally:
        await runtime.stop()
        runtime.db.close()


# ---------------------------------------------------------------------------
# conf12: long-line spills are readable to the last character
# ---------------------------------------------------------------------------


def test_the_wrap_width_and_read_cap_match_read_file():
    # spill() lays its saved copy out for read_file; if read_file's limits
    # move, these must move with them.
    assert ce.SPILL_WRAP_CHARS == file_tools.LINE_CHAR_CAP
    assert ce.SCRATCH_READ_CAP_BYTES == file_tools.READ_CAP_BYTES


def _one_line_json(n: int = 400) -> str:
    issues = [{"id": i, "title": f"issue number {i}", "state": "open",
               "labels": ["bug", "triage"], "body": "x" * 60} for i in range(n)]
    return json.dumps(issues)                       # no indent: ONE line


async def _follow_pointer(ctx, excerpt: str) -> list[str]:
    """Every line read_file shows, following the spill pointer and then
    each "[showing lines a-b of N; read more with start_line=...]"."""
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=False,
                                        mcp_specs=[], checkpoints_available=False)
    found = re.search(r'read_file\(path="(@scratch/[^"]+)", start_line=(\d+), '
                      r'end_line=(\d+)\)', excerpt)
    assert found, excerpt
    path, start = found.group(1), 1      # from line 1: the excerpt's head too
    shown: list[str] = []
    for _ in range(1000):
        prepared = await registry.prepare(
            tool_call("read_file", {"path": path, "start_line": start}), ctx)
        out = await registry.execute(prepared, ctx)
        assert out.ok, out.text
        more = None
        for line in out.text.split("\n"):
            notice = re.match(r"\[showing lines \d+-(\d+) of \d+; read more with "
                              r"start_line=(\d+)\]", line)
            if notice:
                more = int(notice.group(2))
                continue
            number, _, text = line.partition("\t")
            assert number.strip().isdigit(), line
            assert not text.endswith(file_tools.LINE_TRUNCATED), \
                "read_file had to cut a line of the saved copy"
            shown.append(text)
        if more is None:
            return shown
        start = more
    raise AssertionError("the read-more notices never ended")


async def test_a_one_line_spill_is_readable_to_its_last_character(tmp_path):
    text = _one_line_json()
    assert "\n" not in text and len(text) > 50_000
    session = tool_session(sandbox="none", workspace_kind="none")
    ctx, _ = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                     session=session)
    directory = scratch_dir_for(ctx.scratch_root, session["id"])
    hs = HarnessSettings()
    excerpt, name = ce.spill(
        text, threshold_bytes=hs.spill_threshold_bytes,
        threshold_tokens=hs.spill_threshold_tokens, head_lines=hs.spill_head_lines,
        tail_lines=hs.spill_tail_lines,
        write=lambda t: write_spill(directory, 3, "mcp__gh__list", t))
    assert name is not None
    shown = await _follow_pointer(ctx, excerpt)
    # Every character, in order: the split points are the only difference.
    assert "".join(shown) == text
    assert "issue number 399" in "".join(shown)
    # The pointer says how the saved copy is laid out.
    assert f"longer than {ce.SPILL_WRAP_CHARS} characters" in excerpt


async def test_mixed_long_and_short_lines_keep_their_order_and_newlines(tmp_path):
    text = ("header line\n" + "A" * 4500 + "\nmiddle\n" + "B" * 2000 + "\n"
            + "C" * 2001 + "\n" + "tail\n") * 8
    session = tool_session(sandbox="none", workspace_kind="none")
    ctx, _ = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                     session=session)
    directory = scratch_dir_for(ctx.scratch_root, session["id"])
    excerpt, name = ce.spill(text, threshold_bytes=16384, threshold_tokens=4096,
                             head_lines=5, tail_lines=5,
                             write=lambda t: write_spill(directory, 1, "run_shell", t))
    saved = (directory / name).read_text()
    shown = await _follow_pointer(ctx, excerpt)
    assert shown == ce.split_lines(saved)
    # Only lines over the width were split; the rest are untouched.
    assert all(len(line) <= ce.SPILL_WRAP_CHARS for line in saved.split("\n"))
    assert saved.replace("\n", "") == text.replace("\n", "")
    assert saved.endswith("tail\n")
    # The counts in the excerpt are the saved copy's, and say so.
    total = len(ce.split_lines(saved))
    assert f"Full output ({total} lines) saved as @scratch/{name}" in excerpt
    assert f"{len(text.encode())} bytes" in excerpt


def test_output_with_no_long_line_is_saved_byte_for_byte():
    text = "".join(f"row {i}\n" for i in range(5000))
    written: list[str] = []
    excerpt, _ = ce.spill(text, threshold_bytes=16384, threshold_tokens=4096,
                          head_lines=40, tail_lines=40,
                          write=lambda t: written.append(t) or "n.txt")
    assert written == [text]
    assert "longer than" not in excerpt


def test_a_saved_copy_past_read_files_cap_says_what_cannot_be_read():
    line = "z" * 1999 + "\n"                        # 2000 bytes a line
    text = line * (ce.SCRATCH_READ_CAP_BYTES // 2000 + 600)
    written: list[str] = []
    excerpt, _ = ce.spill(text, threshold_bytes=16384, threshold_tokens=4096,
                          head_lines=40, tail_lines=40,
                          write=lambda t: written.append(t) or "big.txt")
    readable = ce.SCRATCH_READ_CAP_BYTES // 2000      # whole lines in 4 MB
    assert (f"read_file reads only the first 4 MB of a file: lines 1-{readable} "
            "of this one") in excerpt
    assert written == [text]


# ---------------------------------------------------------------------------
# conf20: cards expired by restart recovery are audited like the gate's
# ---------------------------------------------------------------------------


def _session(db: Database, status: str, created_by: str | None = "alice") -> str:
    sid = new_session_id()
    db.create_harness_session({
        "id": sid, "title": "t", "created_by": created_by, "workspace_kind": "none",
        "workspace_root": None, "instance_id": None, "sandbox": "none",
        "model_ref": "m", "status": status, "system_prompt": "s", "tools_json": "[]",
        "system_prompt_hash": "h", "tool_mode": "native", "tool_mode_reason": "r",
        "context_window": 32768, "context_window_source": "server",
        "max_output_tokens": 16384, "temperature": None, "gated_classes": [],
        "mcp_servers": []})
    return sid


def _expired_rows(db: Database) -> list[dict]:
    return [json.loads(row["detail"]) for row in reversed(db.list_audit())
            if row["action"] == "harness_approval_expired"]


def test_restart_recovery_audits_every_card_it_expires(db):
    store = HarnessStore(db)
    waiting = _session(db, "waiting_approval", created_by="alice")
    running = _session(db, "running", created_by=None)
    card_a = db.create_approval(f"harness:{waiting}", 2, "shell_mutating",
                                {"tool": "run_shell", "call_id": "c1",
                                 "preview": {"command": "rm -rf build"}})
    card_b = db.create_approval(f"harness:{running}", 5, "gpu_spend",
                                {"tool": "manifold_ops"})
    autopilot = db.create_agent_run(goal="g", brain_instance_id="i", brain_model="m",
                                    max_steps=1)
    other = db.create_approval(autopilot, 1, "launch_gpu", {})

    assert sorted(store.recover_after_restart()) == sorted([waiting, running])

    rows = {row["approval_id"]: row for row in _expired_rows(db)}
    assert set(rows) == {card_a, card_b}               # not the Autopilot card
    # The gate's detail shape: session, approval_id, class, tool, reason,
    # and the principal it acted for. Never the command or its preview.
    assert rows[card_a] == {"session": waiting, "approval_id": card_a,
                            "class": "shell_mutating", "tool": "run_shell",
                            "reason": RESTART_CAUSE, "by": "alice"}
    assert rows[card_b] == {"session": running, "approval_id": card_b,
                            "class": "gpu_spend", "tool": "manifold_ops",
                            "reason": RESTART_CAUSE}   # created_by unknown: absent
    assert "rm -rf" not in json.dumps(list(rows.values()))
    assert db.get_approval(other)["status"] == "pending"
    actors = {row["actor"] for row in db.list_audit()
              if row["action"] == "harness_approval_expired"}
    assert actors == {"harness"}


def test_a_card_decided_meanwhile_is_not_audited_as_expired(db, monkeypatch):
    store = HarnessStore(db)
    sid = _session(db, "waiting_approval")
    approved = db.create_approval(f"harness:{sid}", 1, "shell_mutating",
                                  {"tool": "run_shell"})
    left = db.create_approval(f"harness:{sid}", 1, "shell_mutating",
                              {"tool": "run_shell"})
    real = db.decide_approval

    def decide(approval_id, status):
        # A human approves the first card just before recovery reaches it.
        if approval_id == approved and status == "expired":
            real(approved, "approved")
        return real(approval_id, status)
    monkeypatch.setattr(db, "decide_approval", decide)

    events: list[tuple[str, str, dict]] = []
    expired = store.expire_session_approvals(
        sid, RESTART_CAUSE, by="alice",
        publish=lambda s, kind, data: events.append((s, kind, data)) or 0)

    assert expired == [left]
    assert [row["approval_id"] for row in _expired_rows(db)] == [left]
    assert db.get_approval(approved)["status"] == "approved"
    # Each card's event says what really became of it.
    assert {kind for _, kind, _ in events} == {"approval_decided"}
    assert {data["approval_id"]: data["status"] for _, _, data in events} == {
        approved: "approved", left: "expired"}
    # Nothing is left pending, and a second pass expires nothing.
    assert store.expire_session_approvals(sid, RESTART_CAUSE) == []


def test_the_summarizer_is_asked_to_copy_constraints_word_for_word():
    # Same class as conf10 for a summary that succeeds: an older
    # instruction leaves the tail, and a paraphrase can lose its constraint.
    from app.harness import prompts

    goal = prompts.COMPACTION_PROMPT.split("## Goal\n", 1)[1].split("\n", 1)[0]
    assert "word for word" in goal
