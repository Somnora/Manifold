"""Phase 119, review round 2: regression tests for the tool-side findings.

- conf4: a termination whose cloud call got NO usable answer (a timeout, a
  5xx) may have gone through. Its tool result and its audit row say ok=None
  (unknown) with a sentence that says so, never ok=False. A real refusal
  (a 4xx, a revoked key, a guard) stays ok=False.
- conf14: compaction in a tool loop keeps the user's current request word
  for word after the summary (whenever it fits the tail budget), instead
  of leaving it to a paraphrase.
- conf19: the MCP bridge docstrings and the skill recipe describe the
  round-1 and round-2 behaviour (access_revoked; a message whose run waits
  for a rollback), and the long-poll keeps a follower waiting for that run.

Everything runs against mocks: MockLambdaClient, a RealShadeformProvider
over httpx.MockTransport (no network), a ScriptedModel, and pure
context-engine rows.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import random
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import app.mcp_server as mcp_server
from app.harness import context_engine as ce
from app.harness.tools import ToolRegistry, manifold_ops
from app.harness.workspace import NullWorkspace
from app.lambda_api import LambdaAPIError
from app.providers.shadeform_provider import RealShadeformProvider
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    make_manifold_services,
    make_tool_context,
    tool_call,
    tool_session,
    wait_run_end,
)

SID = "hs_tooltest001"
FULL = ToolRegistry.for_session(workspace_kind="none", manifold_ops=True, mcp_specs=[],
                                checkpoints_available=False)
SHADEFORM_ID = "12345678-1234-1234-1234-123456789abc"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


async def ops_env(tmp_path, orchestrator, db):
    """A no-workspace session with manifold_ops over the real Orchestrator."""
    services = make_manifold_services(orchestrator=orchestrator, db=db)
    ctx, rec = await make_tool_context(
        NullWorkspace(), scratch_root=tmp_path / "s",
        session=tool_session(sandbox="none", workspace_kind="none"), services=services)
    return SimpleNamespace(ctx=ctx, rec=rec)


async def terminate(env, instance_id: str):
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "terminate_instance", "args": {"instance_id": instance_id}}), env.ctx)
    assert prepared.error is None, prepared.error
    return await FULL.execute(prepared, env.ctx)


# == conf4: a cloud that did not answer is not a cloud that refused =============================


def shadeform_box(orchestrator, db, delete_answer, *, accepted: bool = True):
    """An active Manifold launch on a RealShadeformProvider whose HTTP is a
    MockTransport. `delete_answer(request)` plays Shadeform's reply to the
    delete POST (a Response, or an httpx exception to raise). `accepted`:
    whether Shadeform really started deleting (the box then reads
    'deleting'). Returns the list the delete POSTs are recorded in."""
    deletes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/info"):
            deleting = bool(deletes) and accepted
            return httpx.Response(200, json={
                "id": SHADEFORM_ID, "status": "deleting" if deleting else "active",
                "tags": ["manifold"]})
        if request.method == "POST" and request.url.path.endswith("/delete"):
            deletes.append(SHADEFORM_ID)
            answer = delete_answer(request)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return httpx.Response(404)

    provider = RealShadeformProvider("test-key", transport=httpx.MockTransport(handler),
                                     timeout_seconds=1.0)
    orchestrator.providers.register("shadeform", provider)
    launch_id = db.create_launch(requested_type="A100", region="us-east", filesystem=None,
                                 connection_mode="direct-ssh", hourly_rate_cents=100,
                                 provider="shadeform")
    db.update_launch(launch_id, lambda_instance_id=SHADEFORM_ID, status="active")
    return deletes


@pytest.mark.parametrize("answer", [
    lambda request: httpx.ReadTimeout("no answer", request=request),
    lambda request: httpx.Response(502, text="Bad Gateway"),
    lambda request: httpx.Response(503, json={"error": "try later"}),
], ids=["timeout", "502", "503"])
async def test_a_terminate_whose_delete_got_no_answer_is_unknown_not_failed(
        tmp_path, orchestrator, db, answer):
    deletes = shadeform_box(orchestrator, db, answer)
    env = await ops_env(tmp_path, orchestrator, db)
    out = await terminate(env, SHADEFORM_ID)
    assert deletes == [SHADEFORM_ID], "the delete reached the cloud"
    assert out.ok is None, out
    assert "may have taken effect" in out.text
    assert "Shadeform" in out.text            # the provider's own sentence is kept
    assert env.rec.audit_rows("harness_op")[-1] == {
        "session": SID, "tool": "manifold_ops", "ok": None, "op": "terminate_instance"}


async def test_a_lambda_5xx_after_the_box_was_terminated_is_unknown(
        tmp_path, orchestrator, db, mock_client, monkeypatch):
    env = await ops_env(tmp_path, orchestrator, db)
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        created_by="tester")
    instance_id = (await orchestrator.wait_for_launch(launch["id"]))["lambda_instance_id"]
    real_terminate = mock_client.terminate_instance

    async def accepted_then_503(iid):
        await real_terminate(iid)               # Lambda did it ...
        raise LambdaAPIError("http/503", "Service Unavailable", status=503)  # ... then 503

    monkeypatch.setattr(mock_client, "terminate_instance", accepted_then_503)
    try:
        out = await terminate(env, instance_id)
        assert mock_client.instances[instance_id].status == "terminated"
        assert out.ok is None, out
        assert "may have taken effect" in out.text
        assert env.rec.audit_rows("harness_op")[-1]["ok"] is None
    finally:
        await orchestrator.shutdown()


@pytest.mark.parametrize("answer,expected", [
    # Shadeform answered "no" (409) and the box is still active: refused.
    (lambda request: httpx.Response(409, json={"error": "busy"}), "is NOT terminated"),
    # A key that was revoked: Shadeform refused the request outright.
    (lambda request: httpx.Response(401, json={"error": "bad key"}), "refused the API key"),
], ids=["409", "401"])
async def test_a_terminate_the_cloud_refused_is_still_a_plain_failure(
        tmp_path, orchestrator, db, answer, expected):
    shadeform_box(orchestrator, db, answer, accepted=False)
    env = await ops_env(tmp_path, orchestrator, db)
    out = await terminate(env, SHADEFORM_ID)
    assert out.ok is False, out
    assert expected in out.text
    assert "may have taken effect" not in out.text
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is False


@pytest.mark.parametrize("error", [
    LambdaAPIError("global/object-does-not-exist", "Instance x not found", status=404),
    LambdaAPIError("global/rate-limited", "Too many requests", status=429),
    # The placeholder client of an install with no Lambda key: nothing was sent.
    LambdaAPIError("manifold/not-configured", "No Lambda API key configured.", status=503),
], ids=["404", "429", "not-configured"])
async def test_a_lambda_answer_that_refused_is_still_a_plain_failure(
        tmp_path, orchestrator, db, mock_client, monkeypatch, error):
    env = await ops_env(tmp_path, orchestrator, db)

    async def refused(iid):
        raise error

    monkeypatch.setattr(mock_client, "terminate_instance", refused)
    out = await terminate(env, "i-refused")
    assert out.ok is False, out
    assert "may have taken effect" not in out.text
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is False


async def test_a_launch_refused_by_an_unreachable_cloud_is_still_a_plain_failure(
        tmp_path, orchestrator, db, monkeypatch):
    # request_launch only ADMITS a launch: every cloud call it makes before
    # it returns is a read, and the create itself runs in a background task
    # that reports through the launch row. A cloud that did not answer a
    # read started nothing.
    from app.providers.base import ProviderUnreachable
    env = await ops_env(tmp_path, orchestrator, db)

    async def unreachable(**kwargs):
        raise ProviderUnreachable("Shadeform did not answer within 30s (GET /instances/types).")

    monkeypatch.setattr(orchestrator, "request_launch", unreachable)
    prepared = await FULL.prepare(tool_call("manifold_ops", {"op": "launch_gpu", "args": {
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"}}), env.ctx)
    out = await FULL.execute(prepared, env.ctx)
    assert out.ok is False, out
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is False


async def test_an_interrupted_terminate_whose_delete_got_no_answer_is_audited_unknown(
        tmp_path, orchestrator, db):
    reached, release = asyncio.Event(), asyncio.Event()
    deletes = shadeform_box(
        orchestrator, db, lambda request: httpx.ReadTimeout("no answer", request=request))
    env = await ops_env(tmp_path, orchestrator, db)
    provider = orchestrator.providers.get_provider("shadeform")
    real_send = provider._send

    async def held_send(method, path, **kwargs):
        if path.endswith("/delete"):
            reached.set()
            await release.wait()          # the user interrupts while this waits
        return await real_send(method, path, **kwargs)

    provider._send = held_send
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "terminate_instance", "args": {"instance_id": SHADEFORM_ID}}), env.ctx)
    task = asyncio.create_task(FULL.execute(prepared, env.ctx))
    await asyncio.wait_for(reached.wait(), 10)
    task.cancel()                         # the user clicks Interrupt now
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    assert await manifold_ops.finish_in_flight(timeout=5) == 0
    assert deletes == [SHADEFORM_ID]
    assert env.rec.audit_rows("harness_op") == [
        {"session": SID, "tool": "manifold_ops", "ok": None, "op": "terminate_instance",
         "finished_after_interrupt": True}]


# == conf14: the user's current request survives compaction word for word ======================
#
# One instruction, then many tool steps: the coding agent's normal shape.
# Before the fix the kept tail held only the newest tool groups, so the
# instruction went to the summarizer and reached the next request only as a
# paraphrase (or a cut line of the fallback digest).

INSTRUCTION = ("Refactor the parser in f0.py to f5.py. "
               "FINAL-REQUIREMENT: never touch config.yaml.")


class Rows:
    """Turn rows shaped like HarnessStore returns them."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, role: str, content: str | None = None, **fields) -> dict:
        row = {"id": len(self.rows) + 1, "session_id": "hs_r2", "role": role,
               "step_index": len(self.rows), "content": content,
               "reasoning_content": None, "tool_calls": None, "tool_call_id": None,
               "tool_name": None, "usage": None, "cached_tokens": None, "meta": {}}
        row.update(fields)
        self.rows.append(row)
        return row

    def read(self, name: str, size: int = 400) -> None:
        """One read_file call and its result."""
        self.add("assistant", f"reading {name}", tool_calls=[
            {"id": f"c_{name}", "name": "read_file",
             "arguments": json.dumps({"path": name})}])
        self.add("tool", "r" * size, tool_call_id=f"c_{name}", tool_name="read_file",
                 meta={"ok": True})

    def compact(self, plan, summary: str = "## Goal\nthe summary") -> None:
        """What the runtime and add_harness_compaction do with a plan."""
        to_summarize, kept = plan
        start, through = ce.compaction_range(to_summarize)
        self.add("compaction", ce.compaction_turn_content(summary, [], (start, through)),
                 meta={"covers_from_step": start, "covers_through_step": through})
        for turn in kept:
            fields = {k: v for k, v in turn.items() if k not in ("id", "step_index", "role")}
            fields["meta"] = {**turn["meta"], "copied_from_step": turn["step_index"]}
            self.add(turn["role"], **fields)


def instruction_then_reads(n: int = 5) -> tuple[Rows, dict]:
    t = Rows()
    instruction = t.add("user", INSTRUCTION, meta={"reminder": "Step 1 of at most 100."})
    for k in range(n):
        t.read(f"f{k}.py")
    return t, instruction


def test_an_instruction_followed_by_tool_steps_is_kept_word_for_word():
    t, instruction = instruction_then_reads(5)
    # The default keep_recent_turns, no token pressure at all.
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=8)
    assert kept[0] is instruction
    assert [turn["role"] for turn in kept[1:]] == ["assistant", "tool"] * 4
    # The summarizer still sees it (the summary's goal), and the range
    # the summary covers is unchanged.
    assert to_summarize == t.rows[:3]


def test_the_kept_request_counts_against_the_tail_budget():
    t, instruction = instruction_then_reads(5)

    def estimate(turn):
        return len(turn.get("content") or "")

    note = ce.estimate_tokens_text(ce.REPEATED_REQUEST_NOTE)
    newest = t.rows[-2:]                          # the pending call and its result
    pending = sum(estimate(turn) for turn in newest)
    # Room for the pending group and the instruction, not for an older group:
    # the older group is summarized first, the instruction stays.
    budget = pending + estimate(instruction) + note
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=8,
                                            max_tail_tokens=budget, estimate=estimate)
    assert kept == [instruction] + newest
    # No room for it next to the pending group: it is left to the summary
    # (the pending turns always come first), never squeezed past the budget.
    _, kept = ce.plan_compaction(t.rows, keep_recent=8, max_tail_tokens=budget - 1,
                                 estimate=estimate)
    assert kept == newest


def test_steering_is_kept_too_and_the_newest_message_wins_when_space_is_short():
    t, instruction = instruction_then_reads(2)
    steer = t.add("user", "Also: keep the public names unchanged.")
    for k in range(2, 6):
        t.read(f"f{k}.py")
    _, kept = ce.plan_compaction(t.rows, keep_recent=2)
    assert kept[:2] == [instruction, steer]

    def estimate(turn):
        return len(turn.get("content") or "")

    note = ce.estimate_tokens_text(ce.REPEATED_REQUEST_NOTE)
    budget = sum(estimate(turn) for turn in t.rows[-2:]) + estimate(steer) + note
    _, kept = ce.plan_compaction(t.rows, keep_recent=2, max_tail_tokens=budget,
                                 estimate=estimate)
    assert kept == [steer] + t.rows[-2:]


def test_a_request_already_answered_is_not_repeated():
    t, _ = instruction_then_reads(2)
    t.add("assistant", "Done with the first request.")
    second = t.add("user", "Now update the README.")
    for k in range(2, 7):
        t.read(f"r{k}.md")
    _, kept = ce.plan_compaction(t.rows, keep_recent=4)
    assert [turn for turn in kept if turn["role"] == "user"] == [second]


def test_manifold_notes_are_not_the_users_words():
    t, instruction = instruction_then_reads(1)
    t.add("assistant", "half an answ", meta={"interrupted": True})
    t.add("user", "[Your previous reply was interrupted. Continue.]",
          meta={"synthetic": "resume_note"})
    for k in range(1, 6):
        t.read(f"f{k}.py")
    _, kept = ce.plan_compaction(t.rows, keep_recent=4)
    # The interrupted reply is not a finished answer: the instruction is
    # still the request being worked on. The resume note is Manifold's.
    assert [turn for turn in kept if turn["role"] == "user"] == [instruction]


def test_the_repeated_request_is_sent_after_the_summary_with_a_note_and_stays_put():
    session = {"system_prompt": "sys", "tools_json": "[]", "tool_mode": "native"}
    t, instruction = instruction_then_reads(5)
    t.compact(ce.plan_compaction(t.rows, keep_recent=8))
    t.rows[-1]["meta"] = {**t.rows[-1]["meta"], "reminder": "Step 7 of at most 100."}
    after = ce.build_messages(session, t.rows, replay_reasoning=True)
    summary_and_request = after[1]["content"]
    assert summary_and_request.startswith("<compaction_summary")
    # Word for word, right after the summary, behind a note that says it
    # is not new; the stale status of the original is not repeated.
    assert summary_and_request.endswith(
        ce.COMPACTION_CLOSE + "\n\n" + ce.REPEATED_REQUEST_NOTE + "\n\n" + INSTRUCTION)
    assert "Step 1 of at most 100." not in summary_and_request
    assert [m["role"] for m in after[2:]] == ["assistant", "tool"] * 4
    # Prefix cache: the next request extends this one byte for byte.
    t.read("f5.py")
    later = ce.build_messages(session, t.rows, replay_reasoning=True)
    assert later[:len(after)] == after


def test_a_tail_user_message_gets_no_note():
    # A user message that sits in the kept tail is in its place already.
    session = {"system_prompt": "sys", "tools_json": "[]", "tool_mode": "native"}
    t = Rows()
    t.add("user", "first")
    for k in range(4):
        t.read(f"f{k}.py")
    t.add("assistant", "Finished.")
    t.add("user", "next question")
    t.compact(ce.plan_compaction(t.rows, keep_recent=2))
    sent = ce.build_messages(session, t.rows, replay_reasoning=True)
    assert ce.REPEATED_REQUEST_NOTE not in json.dumps(sent)
    assert sent[-1]["content"].endswith("next question")


def test_the_request_survives_a_second_compaction():
    session = {"system_prompt": "sys", "tools_json": "[]", "tool_mode": "native"}
    t, _ = instruction_then_reads(5)
    t.compact(ce.plan_compaction(t.rows, keep_recent=8))
    for k in range(5, 12):
        t.read(f"f{k}.py")
    plan = ce.plan_compaction(t.rows, keep_recent=4)
    assert plan is not None
    t.compact(plan, summary="## Goal\nthe second summary")
    sent = ce.build_messages(session, t.rows, replay_reasoning=True)
    assert sent[1]["content"].count(INSTRUCTION) == 1
    assert sent[1]["content"].endswith(ce.REPEATED_REQUEST_NOTE + "\n\n" + INSTRUCTION)


def test_when_keeping_the_request_leaves_nothing_to_shrink_it_is_summarized():
    t = Rows()
    t.add("compaction", '<compaction_summary covers_steps="0-9">\nx\n</compaction_summary>',
          meta={"covers_from_step": 0, "covers_through_step": 9})
    request = t.add("user", INSTRUCTION, meta={"copied_from_step": 0})
    t.read("f9.py")
    # Keeping the request would leave only the old summary to summarize,
    # which shrinks nothing. The context must shrink somewhere (a server
    # said it overflowed): the request goes to the summary, as before the
    # fix, rather than every such compaction becoming a pause.
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=1)
    assert to_summarize == t.rows[:2] and request in to_summarize
    assert kept == t.rows[2:]
    # The same with no summary at all: one instruction, one tool group.
    t = Rows()
    request = t.add("user", "go")
    t.read("README.md")
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=1, max_tail_tokens=10**6)
    assert (to_summarize, kept) == ([request], t.rows[1:])
    # With a steer too, only the oldest message gives way: the newest stays.
    t = Rows()
    first = t.add("user", "go")
    steer = t.add("user", "and never touch config.yaml")
    t.read("README.md")
    to_summarize, kept = ce.plan_compaction(t.rows, keep_recent=1)
    assert to_summarize == [first, steer]
    assert kept == [steer] + t.rows[2:]


@pytest.mark.parametrize("summarizer_fails", [False, True], ids=["model-summary", "fallback"])
async def test_a_compaction_in_a_tool_loop_keeps_the_instruction_in_the_next_request(
        tmp_path, summarizer_fails):
    admin = {"principal": "root-admin", "role": "admin"}
    repo = make_git_repo(tmp_path / "repo",
                         {f"f{i}.py": f"value_{i} = 1\n" * 250 for i in range(6)})
    model = ScriptedModel(summaries=[Reply(error="summarizer exploded", status=500)]
                          if summarizer_fails else [])
    runtime = build_runtime(tmp_path, model)       # default keep_recent_turns
    holder: dict = {}

    def read(i):
        return Reply(tool_calls=[call("read_file", {"path": f"f{i}.py"})])

    def shrink_then_read(payload):
        # The request after this one is just over the threshold: the
        # compaction fires in the middle of the tool loop.
        runtime.db.update_harness_session(
            holder["sid"], context_window=int(ce.estimate_tokens(payload) / 0.78 * 1.15))
        return read(4)

    model.push(read(0), read(1), read(2), read(3), shrink_then_read, read(5),
               Reply(content="Done."))
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo),
             "context_window": 1_000_000}, **admin)
        holder["sid"] = view["id"]
        await runtime.send_message(view["id"], INSTRUCTION, **admin)
        row = await wait_run_end(runtime, view["id"])
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        turns = runtime.db.list_harness_turns(view["id"])
        assert [t["role"] for t in turns].count("compaction") == 1
        after = next(p["messages"] for p in model.payloads
                     if p["messages"][1]["content"].startswith("<compaction_summary"))
        assert after[1]["content"].endswith(ce.REPEATED_REQUEST_NOTE + "\n\n" + INSTRUCTION)
    finally:
        await runtime.stop()
        runtime.db.close()


def _random_session(seed: int) -> Rows:
    """Instructions, steering, tool groups of 1-3 calls, finished answers,
    an interrupted reply with its resume note: the shapes a run produces."""
    rng = random.Random(seed)
    t = Rows()
    t.add("user", f"instruction {seed}")
    for k in range(rng.randint(3, 14)):
        shape = rng.random()
        if shape < 0.55:
            calls = [{"id": f"s{k}c{i}", "name": "read_file",
                      "arguments": json.dumps({"path": f"f{k}{i}"})}
                     for i in range(rng.randint(1, 3))]
            t.add("assistant", f"step {k}", tool_calls=calls)
            for c in calls:
                t.add("tool", "r" * rng.choice([10, 200, 900]), tool_call_id=c["id"],
                      tool_name="read_file", meta={"ok": True})
        elif shape < 0.7:
            t.add("user", f"steer {k}")
        elif shape < 0.85:
            t.add("assistant", f"answer {k}")
            t.add("user", f"next instruction {k}")
        else:
            t.add("assistant", "half an answ", meta={"interrupted": True})
            t.add("user", "[continue]", meta={"synthetic": "resume_note"})
    return t


@pytest.mark.parametrize("seed", range(40))
def test_a_kept_request_never_breaks_the_tail_rules(seed):
    t = _random_session(seed)

    def estimate(turn):
        return len(turn.get("content") or "")

    note = ce.estimate_tokens_text(ce.REPEATED_REQUEST_NOTE)
    active = ce.active_turns(t.rows)
    pending = active[ce.pending_start(active):]
    request = [active[i] for i in ce.current_request(active)]
    for keep_recent in (0, 1, 2, 4, 8):
        for budget in (None, 0, 300, 1500, 10**6):
            plan = ce.plan_compaction(t.rows, keep_recent=keep_recent,
                                      max_tail_tokens=budget, estimate=estimate)
            if plan is None:
                continue
            to_summarize, kept = plan
            pinned = [turn for turn in kept if turn in to_summarize]
            tail = kept[len(pinned):]
            # The summarized part is a prefix, the tail the rest, in order.
            assert to_summarize + tail == active
            # Only the user's own current request is ever kept twice.
            assert all(turn in request for turn in pinned)
            # Every pending turn is in the tail, and no tool group is split.
            assert tail[-len(pending):] == pending or not pending
            if tail:
                assert tail[0]["role"] in ("user", "assistant")
            for index, turn in enumerate(tail):
                if turn["role"] == "tool":
                    owner = next(tail[j] for j in range(index - 1, -1, -1)
                                 if tail[j]["role"] == "assistant")
                    assert turn["tool_call_id"] in {c["id"] for c in owner["tool_calls"]}
            # Under a budget the repeated request fits it with the tail.
            if budget is not None and pinned:
                assert (sum(estimate(turn) for turn in tail)
                        + sum(estimate(turn) + note for turn in pinned)) <= budget


# == conf19: the agent-facing contract says what round 1 (and round 2) made true ===============


SKILL = Path(__file__).resolve().parents[2] / "docs" / "manifold-skill.md"


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_bridge_says_access_revoked_needs_an_admin_before_resume():
    advice = mcp_server.HARNESS_NEXT_STEP["access_revoked"]
    resume_doc = _flat(inspect.getdoc(mcp_server.harness_resume))
    for text in (advice, resume_doc):
        assert "409" in text and "admin" in text
    # The paused reasons do not promise that resume always continues.
    assert "pauses again" in mcp_server.HARNESS_NEXT_STEP["context_exhausted"]


def test_the_bridge_says_a_queued_message_may_wait_for_a_rollback():
    send_doc = _flat(inspect.getdoc(mcp_server.harness_send_message))
    start_doc = _flat(inspect.getdoc(mcp_server.harness_start_session))
    wait_doc = _flat(inspect.getdoc(mcp_server.harness_wait_events))
    # The old promise, unqualified: "...starts a new run (started=true). Then..."
    assert "(started=true). Then" not in send_doc
    assert "deferred" in send_doc and "waiting_for_rollback" in send_doc
    assert "waiting_for_rollback" in start_doc
    # Following goes on while a session's run waits for a rollback.
    assert ("call harness_wait_events again"
            in mcp_server.HARNESS_NEXT_STEP["waiting_for_rollback"])
    for kind in ("steer_queued", "access_revoked"):
        assert kind in wait_doc


def test_the_skill_recipe_matches_the_bridge():
    text = _flat(SKILL.read_text())
    section = text[text.index("### Agent harness sessions"):text.index("### Research keys")]
    assert "access_revoked" in section
    assert "waiting_for_rollback" in section
    # The old, unqualified promise for every paused reason.
    assert "says why; `harness_resume` continues" not in section


async def test_the_long_poll_waits_while_a_run_waits_for_a_rollback(tmp_path):
    # A session at rest whose message waits for a rollback of its workspace
    # has a run coming: the long-poll parks for it like a running one,
    # instead of answering at once and ending the documented loop early.
    from asgi_lifespan import LifespanManager
    application = build_harness_app(tmp_path, ScriptedModel())
    async with LifespanManager(application) as manager:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=manager.app),
                                   base_url="http://manifold.test")
        try:
            sid = (await client.post("/harness/sessions", json={"model": "m"})).json()["id"]
            harness = application.state.harness
            harness.db.set_harness_status(sid, "idle", "waiting_for_rollback")
            cursor = harness.db.harness_events_after(sid, 0, limit=10_000)
            after = cursor[-1]["id"] if cursor else 0

            async def the_run_starts():
                await asyncio.sleep(0.3)
                harness.db.set_harness_status(sid, "running", None)
                harness.events.publish(sid, "session_status",
                                       {"status": "running", "reason": None})

            starter = asyncio.create_task(the_run_starts())
            page = (await client.get(f"/harness/sessions/{sid}/events", params={
                "stream": "false", "after": after, "wait_seconds": 5})).json()
            await starter
            assert [e["kind"] for e in page["events"]] == ["session_status"], page
            assert page["status"] == "running"
        finally:
            await client.aclose()
