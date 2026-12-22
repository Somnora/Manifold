"""Phase 119, review round 10: regression tests for the runtime ("core") findings.

- conf3: in native mode a reply cut at its token limit inside its tool call
  lost the call silently. The middleware drops a call whose arguments are
  not complete (dropped_calls), and only fallback mode acted on that: in
  native mode the session ended "completed" with the call never run and
  the model never told. Now, in both modes:
  - a reply that tried to call a tool and has no call left gets a repair
    turn saying why (at most twice in a row, like fallback repairs);
  - a reply whose last call was cut off runs NONE of its calls. Each call
    it does hold is answered "not run", with the reason, so the model is
    told in the very next request and nothing from a cut reply changes
    the workspace.
- conf4: the request retried after a context-overflow compaction carried no
  <harness_status> reminder. The retry now goes back through the run loop,
  which compacts, checks the budget and the fit, and attaches the reminder
  exactly as it does before any other request.
- conf5: two sessions share a workspace when one root is at or inside the
  other, not only when the roots are equal. A rollback of a repository is
  refused while a session on a subfolder of it is running or waiting for
  approval, and the subfolder session is told afterwards.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import asyncio

import pytest

from app.harness import HarnessError
from app.harness import context_engine as ce
from tests.harness_support import (
    Reply,
    ScriptedModel,
    call,
    make_git_repo,
    wait_run_end,
    wait_until,
)
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    held_rollback,
    local,
    pending,
    repo,
    runtimes,
    start,
    tool_turns,
)

CUT_ARGS = '{"path": "cut.txt", "content": "line one\\nline two\\nline thr'
HARNESS_STATUS = "<harness_status>"


def turns(runtime, sid: str) -> list[dict]:
    return runtime.db.list_harness_turns(sid)


def repair_turns(runtime, sid: str) -> list[dict]:
    return [t for t in turns(runtime, sid)
            if t["role"] == "user" and t["meta"].get("synthetic")]


def last_message(payload: dict) -> dict:
    return payload["messages"][-1]


# == conf3: a native reply cut inside its tool call ==========================================


async def test_conf3_native_a_cut_only_call_is_told_and_asked_again(tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(content="Writing it now.", tool_calls=[call("write_file", CUT_ARGS)],
              finish="length"),
        Reply(content="I will write it in smaller parts."),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write the file", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["tool_mode"] == "native"
    # The model was asked again, and the second answer ended the run.
    assert len(model.payloads) == 2, [t["role"] for t in turns(runtime, sid)]
    assert row["status"] == "completed"
    assert not (repo / "cut.txt").exists()
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["reason"] == ce.DROPPED_CALL_REASON
    # Round 11 (conf5): native mode gets its own message, not the fallback
    # reason text; the reason stays in meta for the record.
    told = "cut off at a token limit"
    assert told in repair["content"] and "none of the tool calls" in repair["content"]
    # Native mode is not told to write the fallback text protocol.
    assert "<tool_call>" not in repair["content"]
    # The repair turn is what the second request ends with.
    assert told in last_message(model.payloads[1])["content"]


async def test_conf3_native_a_cut_reply_runs_none_of_its_calls(tmp_path, repo, runtimes):
    """The first call was whole, the second was cut: neither runs, both are
    answered, and the model reads why in the next request."""
    model = ScriptedModel([
        Reply(content="Two edits.",
              tool_calls=[call("write_file", {"path": "whole.txt", "content": "first\n"}),
                          call("write_file", CUT_ARGS)],
              finish="length"),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write two files", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert len(model.payloads) == 2
    assert not (repo / "whole.txt").exists() and not (repo / "cut.txt").exists()
    assert runtime.db.list_harness_checkpoints(sid) == []
    (result,) = tool_turns(runtime, sid)
    assert result["tool_name"] == "write_file"
    assert result["meta"]["ok"] is False
    assert result["meta"]["synthetic"] == "reply_cut_off"
    assert result["content"].startswith("Error: not run")
    assert "cut off at a token limit" in result["content"]
    # The next request carries that result as the answer to the call.
    sent = last_message(model.payloads[1])
    assert sent["role"] == "tool" and sent["content"].startswith("Error: not run")


async def test_conf3_native_repairs_are_bounded_like_fallback(tmp_path, repo, runtimes):
    """Two repair turns in a row at most, as in fallback mode (DECISIONS:
    "at most two repair prompts in a row"). The third cut reply ends the run
    paused: "completed" said the file was written (Phase 130)."""
    model = ScriptedModel([
        Reply(content=f"try {n}", tool_calls=[call("write_file", CUT_ARGS)], finish="length")
        for n in range(3)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write the file", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "tool_call_not_run")
    assert len(model.payloads) == 3
    assert len(repair_turns(runtime, sid)) == 2


async def test_conf3_native_a_leaked_text_call_cut_off_is_told(tmp_path, repo, runtimes):
    """A native model that writes its call as <tool_call> text: the gateway
    drops the call of a reply cut at its token limit without counting it."""
    model = ScriptedModel([
        Reply(content='Writing.\n<tool_call>{"name": "write_file", "arguments": '
                      '{"path": "cut.txt", "content": "line one\\nline tw',
              finish="length"),
        Reply(content="ok"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write the file", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["tool_mode"] == "native"
    assert len(model.payloads) == 2
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["reason"] == ce.DROPPED_CALL_REASON


@pytest.mark.parametrize("reply", [
    # A plain answer cut at its token limit: no call was attempted.
    Reply(content="a long answer that was cut", finish="length"),
    # A complete call in a reply cut right after it: it runs.
    Reply(tool_calls=[call("read_file", {"path": "README.md"})], finish="length"),
    # A fenced example of the text protocol is not a call.
    Reply(content='Example:\n```\n<tool_call>{"name": "x"}</tool_call>\n```\n'),
], ids=["plain-text-cut", "complete-call-cut", "fenced-example"])
async def test_conf3_native_ordinary_replies_are_unchanged(tmp_path, repo, runtimes, reply):
    model = ScriptedModel([reply, Reply(content="after the tool")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert repair_turns(runtime, sid) == []
    if reply.tool_calls:
        (result,) = tool_turns(runtime, sid)
        assert result["meta"]["ok"] is True
        assert len(model.payloads) == 2
    else:
        assert len(model.payloads) == 1


async def test_conf3_fallback_repair_wording_is_unchanged(tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(content='Writing it now.\n<tool_call>{"name": "write_file", "arguments": '
                      + CUT_ARGS, finish="length"),
        Reply(content="ok"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write", tool_mode="fallback", **local(repo))
    await wait_run_end(runtime, sid)
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "fallback_repair"
    assert repair["content"].startswith("Your tool call could not be parsed: "
                                        + ce.DROPPED_CALL_REASON)


# == conf4: the retry after an overflow compaction carries the reminder ======================


OVERFLOW = ("This model's maximum context length is 4096 tokens. However, you requested "
            "9000 tokens (8000 in the messages, 1000 in the completion).")


async def test_conf4_the_retry_after_an_overflow_carries_the_reminder(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(content="fits now")])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    compaction = next(t for t in turns(runtime, sid) if t["role"] == "compaction")
    assert compaction["meta"]["trigger"] == "context_length_exceeded"
    retried = model.payloads[-1]
    assert retried["messages"][1]["content"].startswith("<compaction_summary")
    # The newest message of the retried request carries the status block,
    # stored on the copied turn so every later request repeats it.
    assert HARNESS_STATUS in last_message(retried)["content"]
    copied = [t for t in turns(runtime, sid)
              if t["meta"].get("copied_from_step") is not None and t["role"] == "tool"]
    assert copied and copied[-1]["meta"].get("reminder")


async def test_conf4_the_retry_respects_the_token_budget(tmp_path, repo, runtimes):
    """The retry goes through the loop, so a budget reached meanwhile pauses
    before the request instead of sending it."""
    holder: dict = {}

    def overflow_after_lowering_the_budget(payload):
        used = holder["rt"].db.get_harness_session(holder["sid"])["tokens_used"]
        holder["rt"].db.update_harness_session(holder["sid"], token_budget=used + 1)
        return Reply(error=OVERFLOW, status=400)

    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           overflow_after_lowering_the_budget,
                           Reply(content="must not be asked")])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    holder["rt"] = runtime
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    holder["sid"] = view["id"]
    await runtime.send_message(view["id"], "go", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert len(model.payloads) == 2


async def test_conf4_an_overflow_with_nothing_to_compact_still_pauses_at_once(
        tmp_path, repo, runtimes):
    """Unchanged: when compaction has nothing to summarize, the overflow
    pauses without another request."""
    model = ScriptedModel([Reply(error=OVERFLOW, status=400),
                           Reply(content="must not be asked")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "context_exhausted")
    assert len(model.payloads) == 1


async def test_conf4_an_overflow_that_survives_compaction_still_pauses(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(error=OVERFLOW, status=400),
                           Reply(content="must not be asked")])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "context_exhausted")
    assert len(model.payloads) == 3


async def test_conf4_a_later_overflow_gets_its_own_retry(tmp_path, repo, runtimes):
    """"Retry once" is per model call: a successful reply resets it."""
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(tool_calls=[call("read_file", {"path": "app.py"})]),
                           Reply(error=OVERFLOW, status=400),
                           Reply(content="fits again")])
    runtime = runtimes(tmp_path, model, keep_recent_turns=1)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert len(model.payloads) == 5


# == conf5: nested roots share the workspace =================================================


def nested(tmp_path):
    """<tmp>/outer (a plain folder) holding the repository <tmp>/outer/repo,
    which has a subfolder sub/, and a sibling <tmp>/outer/repo-other whose
    name starts with the repository's."""
    outer = tmp_path / "outer"
    outer.mkdir()
    repo_dir = make_git_repo(outer / "repo", {"README.md": "hello\n", "sub/s.txt": "original\n"})
    other = outer / "repo-other"
    other.mkdir()
    return outer, repo_dir, other


async def _edited(runtime, repo_dir) -> tuple[str, dict]:
    sid = await start(runtime, "edit", **local(repo_dir))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    return sid, checkpoint


def _edit_readme() -> list[Reply]:
    return [Reply(tool_calls=[call("write_file", {"path": "README.md", "content": "A edit\n"})]),
            Reply(content="A done")]


async def _waiting(runtime, root, model) -> str:
    """A session on `root` waiting for approval of a mutating shell command."""
    model.push(Reply(tool_calls=[call("run_shell", {"command": "touch made_by_b"})]))
    sid = await start(runtime, "work", **local(root))
    await wait_until(lambda: runtime.db.get_harness_session(sid)["status"]
                     == "waiting_approval", timeout=20)
    return sid


@pytest.mark.parametrize("where", ["subfolder", "parent"])
async def test_conf5_a_rollback_is_refused_while_a_nested_session_waits(
        tmp_path, runtimes, isolate, where):
    outer, repo_dir, _ = nested(tmp_path)
    model = ScriptedModel(_edit_readme())
    runtime = runtimes(tmp_path, model)
    editor, checkpoint = await _edited(runtime, repo_dir)
    root = repo_dir / "sub" if where == "subfolder" else outer
    waiting = await _waiting(runtime, root, model)

    for attempt in (lambda: runtime.rollback(editor, checkpoint["id"], **ADMIN),
                    lambda: runtime.fork(editor, 0, rollback=True, **ADMIN)):
        with pytest.raises(HarnessError) as refused:
            await attempt()
        assert refused.value.status == 409
        assert (f"session {waiting}, whose workspace overlaps this one, is "
                "waiting_approval") in refused.value.message
    assert (repo_dir / "README.md").read_text() == "A edit\n"

    # The git_rollback TOOL is refused the same way.
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="could not roll back"))
    await runtime.send_message(editor, "undo it", **ADMIN)
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    assert tool_turns(runtime, editor)[-1]["content"].startswith("Error: rollback refused")
    assert (repo_dir / "README.md").read_text() == "A edit\n"

    # Once the waiting session has finished, the rollback runs and it is told.
    (card,) = pending(runtime, waiting)
    model.push(Reply(content="B done"))
    runtime.db.decide_approval(card["id"], "denied")
    assert (await wait_run_end(runtime, waiting))["status"] == "completed"
    done = await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    assert done["performed"] is True
    assert (repo_dir / "README.md").read_text() == "hello\n"
    (note,) = runtime.db.take_harness_inbox(waiting)
    assert note["kind"] == "note" and "Workspace rolled back" in note["content"]
    # Its names are the rollback's, relative to the repository's root, and
    # the note says so: the reader's own root is a different folder.
    assert str(repo_dir) in note["content"]


async def test_conf5_a_sibling_whose_name_starts_alike_is_not_a_sharer(
        tmp_path, runtimes, isolate):
    _, repo_dir, other = nested(tmp_path)
    model = ScriptedModel(_edit_readme())
    runtime = runtimes(tmp_path, model)
    editor, checkpoint = await _edited(runtime, repo_dir)
    waiting = await _waiting(runtime, other, model)
    done = await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    assert done["performed"] is True
    assert runtime.db.pending_harness_inbox(waiting) == 0
    (card,) = pending(runtime, waiting)
    model.push(Reply(content="B done"))
    runtime.db.decide_approval(card["id"], "denied")
    assert (await wait_run_end(runtime, waiting))["status"] == "completed"


async def test_conf5_the_same_root_note_is_unchanged(tmp_path, runtimes, isolate):
    """A sharer on the very same root reads the note exactly as before."""
    _, repo_dir, _ = nested(tmp_path)
    model = ScriptedModel(_edit_readme())
    runtime = runtimes(tmp_path, model)
    editor, checkpoint = await _edited(runtime, repo_dir)
    sharer = (await runtime.create_session({"model": "m", **local(repo_dir)}, **ADMIN))["id"]
    await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    (note,) = runtime.db.take_harness_inbox(sharer)
    assert note["content"].startswith("[Workspace rolled back to checkpoint")
    assert str(repo_dir) not in note["content"]


async def test_conf5_a_run_on_a_nested_root_waits_for_the_rollback(
        tmp_path, runtimes, isolate, held_rollback):
    reached, release = held_rollback
    _, repo_dir, _ = nested(tmp_path)
    model = ScriptedModel([*_edit_readme(), Reply(content="sub answered")])
    runtime = runtimes(tmp_path, model)
    editor, checkpoint = await _edited(runtime, repo_dir)
    sub = (await runtime.create_session({"model": "m", **local(repo_dir / "sub")},
                                        **ADMIN))["id"]
    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)
    try:
        sent = await runtime.send_message(sub, "hello", **ADMIN)
        assert sent["started"] is False and sent["deferred"] is True
        with pytest.raises(HarnessError) as refused:
            await runtime.resume(sub, **ADMIN)
        assert refused.value.status == 409
    finally:
        # A held rollback would make the fixture's runtime.stop() wait forever.
        release.set()
    await asyncio.wait_for(rolling, 30)
    await wait_until(lambda: runtime.db.get_harness_session(sub)["status"] == "completed")


async def test_conf5_a_deferred_run_waits_for_every_overlapping_rollback(
        tmp_path, runtimes, isolate):
    """A session on a parent folder overlaps two repositories, each of which
    can be rolled back at once. It starts only when both are free."""
    outer = tmp_path / "outer"
    outer.mkdir()
    one = make_git_repo(outer / "one", {"f.txt": "1\n"})
    two = make_git_repo(outer / "two", {"f.txt": "2\n"})
    model = ScriptedModel([Reply(content="parent answered")])
    runtime = runtimes(tmp_path, model)
    views = [await runtime.create_session({"model": "m", **local(root)}, **ADMIN)
             for root in (one, two, outer)]
    first, second, parent = (runtime.db.get_harness_session(v["id"]) for v in views)
    claim_one = runtime._claim_rollback(first, include_self=False)
    claim_two = runtime._claim_rollback(second, include_self=False)
    sent = await runtime.send_message(parent["id"], "hello", **ADMIN)
    assert sent["deferred"] is True
    runtime._release_rollback(claim_one)
    await asyncio.sleep(0.05)
    assert not runtime.is_running(parent["id"])
    assert runtime.db.get_harness_session(parent["id"])["status_reason"] == "waiting_for_rollback"
    runtime._release_rollback(claim_two)
    await wait_until(lambda: runtime.db.get_harness_session(parent["id"])["status"]
                     == "completed")


@pytest.fixture
def isolate(tmp_path, monkeypatch):
    from tests.harness_support import isolate_home
    isolate_home(monkeypatch, tmp_path)
