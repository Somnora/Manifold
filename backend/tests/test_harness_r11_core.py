"""Phase 119, review round 11: regression tests for the runtime ("core") findings.

- conf0: a cut reply's "not run" answer and the assistant turn's
  meta.max_tokens gave the max_tokens the harness asked for, not the
  smaller one the gateway sent after the server refused the first request
  (prompt + max_tokens did not fit its window). The number told to the
  model, and stored, is now the limit the server received.
- conf1: a native reply that wrote a complete call and then a cut one as
  <tool_call> text, cut at its token limit: the middleware drops both,
  and the model was told only "call 2: ... cut off", so it believed call 1
  ran. Every message about a reply that took no call now says that none of
  the reply's calls ran.
- conf5: native-mode repair messages embedded the fallback reasons, which
  teach the <tool_call> text format and its rules ("must end with its
  <tool_call> blocks") to a model that calls tools through the API. Native
  mode now gets its own two messages, which name no text format.
- contested1 (owner decision): two GPU boxes mounting one persistent
  filesystem at the same /lambda/nfs/... path share the workspace. Remote
  roots under /lambda/nfs overlap across instances by path.
- contested3 (owner decision: make the text true, keep which calls run):
  the "not run" result no longer states a general rule ("no call of a
  reply that was cut off is run") that is false for a native reply cut
  after its calls were complete, which still runs them.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import pytest

from app.gateway_router import Gateway
from app.harness import HarnessError
from app.harness import context_engine as ce
from app.harness import prompts
from app.harness.runtime import workspaces_overlap
from tests.harness_support import (
    FakeGateway,
    Reply,
    ScriptedModel,
    call,
    wait_run_end,
)
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)

CUT_ARGS = '{"path": "cut.txt", "content": "line one\\nline two\\nline thr'
GOOD_TEXT_CALL = ('<tool_call>{"name": "write_file", "arguments": '
                  '{"path": "one.txt", "content": "1\\n"}}</tool_call>')
CUT_TEXT_CALL = ('<tool_call>{"name": "write_file", "arguments": '
                 '{"path": "two.txt", "content": "lots of')

# Words of the fallback text protocol and its rules. A native model calls
# tools through the API and is never taught or told any of them.
FALLBACK_WORDS = ('{"name"', "{...}", "JSON only", "block per call", "own line",
                  "must end with", "code block", "could not be parsed")


def turns(runtime, sid: str) -> list[dict]:
    return runtime.db.list_harness_turns(sid)


def repair_turns(runtime, sid: str) -> list[dict]:
    return [t for t in turns(runtime, sid)
            if t["role"] == "user" and t["meta"].get("synthetic")]


def assistant_turns(runtime, sid: str) -> list[dict]:
    return [t for t in turns(runtime, sid) if t["role"] == "assistant"]


# == conf0: the limit the server received, after the gateway's clamp ========================


class ClampingGateway(FakeGateway):
    """FakeGateway whose chat_stream is the REAL Gateway.chat_stream, so a
    400 "prompt + max_tokens exceeds the window" is clamped and resent
    exactly as in production (plan.clamped_max_tokens)."""

    chat_stream = Gateway.chat_stream
    _until_taken = Gateway._until_taken
    _first_event = staticmethod(Gateway._first_event)
    _body = staticmethod(Gateway._body)
    _again = staticmethod(Gateway._again)

    def _using(self, log, attempt):
        pass

    def _touch(self, instance_id):
        pass

    def _gave_up_on(self, attempt):
        pass


def window_refusal(payload: dict) -> Reply:
    """vLLM's refusal of a request whose prompt fits a 4096 window but
    whose prompt plus max_tokens does not."""
    asked = payload["max_tokens"]
    return Reply(status=400, error=(
        f"This model's maximum context length is 4096 tokens. However, you requested "
        f"{1000 + asked} tokens (1000 in the messages, {asked} in the completion). "
        f"Please reduce the length of the messages or completion."))


async def test_conf0_a_cut_reply_is_told_the_limit_the_server_received(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        window_refusal,
        Reply(content="Writing.", tool_calls=[
            call("write_file", {"path": "made.txt", "content": "x\n"}),
            call("write_file", CUT_ARGS)], finish="length"),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model, gateway=ClampingGateway(model))
    sid = await start(runtime, "write", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    asked, sent = model.payloads[0]["max_tokens"], model.payloads[1]["max_tokens"]
    assert sent < asked                      # the gateway clamped the request
    first = assistant_turns(runtime, sid)[0]
    assert first["meta"]["finish_reason"] == "length"
    # The limit the reply was cut at is what is stored and told.
    assert first["meta"]["max_tokens"] == sent
    assert first["meta"]["requested_max_tokens"] == asked
    (result,) = tool_turns(runtime, sid)
    assert f"at most {sent} output tokens" in result["content"]
    assert str(asked) not in result["content"]
    assert not (repo / "made.txt").exists()


async def test_conf0_a_cut_reply_with_no_call_left_is_told_the_limit_the_server_received(
        tmp_path, repo, runtimes):
    """The native repair note for a cut reply carries the same number."""
    model = ScriptedModel([
        window_refusal,
        Reply(content="Writing.", tool_calls=[call("write_file", CUT_ARGS)],
              finish="length"),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model, gateway=ClampingGateway(model))
    sid = await start(runtime, "write", **local(repo))
    await wait_run_end(runtime, sid)
    sent = model.payloads[1]["max_tokens"]
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "native_repair"
    assert f"at most {sent} output tokens" in repair["content"]


async def test_conf0_an_unclamped_request_records_only_max_tokens(tmp_path, repo, runtimes):
    """Control: with no clamp the stored limit is the one sent, and no
    requested_max_tokens is recorded (it would only repeat it)."""
    model = ScriptedModel([Reply(content="hello")])
    runtime = runtimes(tmp_path, model, gateway=ClampingGateway(model))
    sid = await start(runtime, "hi", **local(repo))
    await wait_run_end(runtime, sid)
    (turn,) = assistant_turns(runtime, sid)
    assert turn["meta"]["max_tokens"] == model.payloads[0]["max_tokens"]
    assert "requested_max_tokens" not in turn["meta"]


# == conf1: every call of a reply that took no call is accounted for =======================


async def test_conf1_native_a_complete_text_call_before_a_cut_one_is_not_left_out(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(content="Writing both.\n" + GOOD_TEXT_CALL + "\n" + CUT_TEXT_CALL,
              finish="length"),
        Reply(content="ok"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write two files", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["tool_mode"] == "native"
    assert not (repo / "one.txt").exists() and not (repo / "two.txt").exists()
    (repair,) = repair_turns(runtime, sid)
    # The record keeps the full reason; the model is told that NONE of the
    # reply's calls ran, with the smaller-arguments advice, and no "call 2".
    assert repair["meta"]["reason"] == "call 2: " + ce.DROPPED_CALL_REASON
    assert "none of the tool calls in it was run" in repair["content"]
    assert "smaller arguments" in repair["content"]
    assert "call 2" not in repair["content"]


async def test_conf1_fallback_a_repair_says_no_call_of_the_reply_ran(tmp_path, repo, runtimes):
    """The same reply in fallback mode: the reason still names call 2 (the
    text protocol is taught there), and the message says that no call of
    the reply ran, so call 1 is not taken to have run."""
    model = ScriptedModel([
        Reply(content="Writing both.\n" + GOOD_TEXT_CALL + "\n" + CUT_TEXT_CALL,
              finish="length"),
        Reply(content="ok"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write two files", tool_mode="fallback", **local(repo))
    await wait_run_end(runtime, sid)
    assert not (repo / "one.txt").exists()
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "fallback_repair"
    assert repair["content"].startswith(
        "Your tool call could not be parsed: call 2: " + ce.DROPPED_CALL_REASON)
    assert "None of the tool calls in that reply was run" in repair["content"]


@pytest.mark.parametrize("reason", [
    ce.DROPPED_CALL_REASON, ce.TOKEN_LIMIT_REASON, ce.UNRECOVERED_CALL_REASON,
    "call 2: invalid JSON inside <tool_call>"])
def test_conf1_the_fallback_message_always_says_no_call_ran(reason):
    """The repair message is sent only when the gateway took no call from
    the reply, so the sentence is true whatever the reason."""
    message = prompts.fallback_repair_message(reason)
    assert message.startswith(f"Your tool call could not be parsed: {reason}. Reply with "
                              "exactly one <tool_call>{...}</tool_call> block per call, "
                              "JSON only.")
    assert message.endswith("None of the tool calls in that reply was run: write again "
                            "every call you still need.")


# == conf5: native mode is never taught the text format ====================================


@pytest.mark.parametrize("content", [
    # Prose that only mentions the tag (invalid JSON inside it, to the gateway).
    "Hermes models wrap calls as <tool_call> ... </tool_call>; not needed here.",
    # A complete call followed by text (the text protocol's "text after").
    GOOD_TEXT_CALL + "\nDone, I think.",
    # A call that does not start its line.
    "Here: " + GOOD_TEXT_CALL,
    # An unknown tool.
    '<tool_call>{"name": "nope", "arguments": {}}</tool_call>',
    # A tag shown in a code block and not closed there, swallowing a call.
    "```\n<tool_call>\n```\n" + GOOD_TEXT_CALL,
], ids=["prose", "text-after", "own-line", "unknown-tool", "open-in-code-block"])
async def test_conf5_native_repair_names_no_text_format(tmp_path, repo, runtimes, content):
    model = ScriptedModel([Reply(content=content), Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["tool_mode"] == "native" and row["status"] == "completed"
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "native_repair"
    assert repair["meta"]["reason"]          # the record keeps the full reason
    for word in FALLBACK_WORDS:
        assert word not in repair["content"], word
    assert repair["content"] == prompts.native_repair_message(cut_off=False, max_tokens=1)
    assert "nothing in it was run" in repair["content"]


@pytest.mark.parametrize("cut_off", [False, True])
def test_conf5_native_messages_name_no_text_format(cut_off):
    message = prompts.native_repair_message(cut_off=cut_off, max_tokens=4096)
    for word in FALLBACK_WORDS:
        assert word not in message, word
    assert ("at most 4096 output tokens" in message) is cut_off


# == contested3: the "not run" result states no false general rule =========================


def test_cont3_the_not_run_result_speaks_only_of_this_reply():
    text = prompts.cut_reply_not_run_result(2048)
    assert text.startswith("Error: not run. ")
    assert "at most 2048 output tokens" in text
    assert "none of this reply's tool calls was run" in text
    # A native reply cut after its calls were complete still runs them, so
    # no rule about every cut reply may be stated.
    assert "a reply that was cut off is run" not in text


async def test_cont3_a_native_reply_cut_after_complete_calls_still_runs_them(
        tmp_path, repo, runtimes):
    """The owner's decision: which calls run is unchanged."""
    model = ScriptedModel([
        Reply(content="Writing.", tool_calls=[
            call("write_file", {"path": "whole.txt", "content": "first\n"})],
              finish="length"),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert (repo / "whole.txt").read_text() == "first\n"
    assert repair_turns(runtime, sid) == []


# == contested1: a persistent filesystem path shared across instances =======================


NFS = "/lambda/nfs/fs1/repo"


@pytest.mark.parametrize("a, b, shared", [
    # The same path on a persistent filesystem, on two instances.
    (("remote_gpu", "inst-A", NFS), ("remote_gpu", "inst-B", NFS), True),
    # Nested on it.
    (("remote_gpu", "inst-A", "/lambda/nfs/fs1"), ("remote_gpu", "inst-B", NFS), True),
    (("remote_gpu", "inst-A", NFS + "/sub"), ("remote_gpu", "inst-B", NFS), True),
    # Two different filesystems, or a sibling whose name starts alike.
    (("remote_gpu", "inst-A", "/lambda/nfs/fs2/repo"), ("remote_gpu", "inst-B", NFS), False),
    (("remote_gpu", "inst-A", NFS + "-other"), ("remote_gpu", "inst-B", NFS), False),
    # A box's own disk is that box's alone.
    (("remote_gpu", "inst-A", "/workspace/ephemeral/repo"),
     ("remote_gpu", "inst-B", "/workspace/ephemeral/repo"), False),
    (("remote_gpu", "inst-A", "/workspace/ephemeral/repo"),
     ("remote_gpu", "inst-B", NFS), False),
    # The same instance: unchanged.
    (("remote_gpu", "inst-A", "/workspace/ephemeral/repo"),
     ("remote_gpu", "inst-A", "/workspace/ephemeral/repo/sub"), True),
    # Other kinds never share across kinds or with "none".
    (("local", None, NFS), ("remote_gpu", "inst-B", NFS), False),
    (("none", None, None), ("none", None, None), False),
])
def test_cont1_persistent_filesystem_roots_overlap_across_instances(a, b, shared):
    assert workspaces_overlap(a, b) is shared
    assert workspaces_overlap(b, a) is shared


async def _remote_pair(runtime, tmp_path, *, b_status: str):
    """Two remote_gpu session rows on instances A and B, both rooted at
    NFS, stored straight into the database (no SSH): the sharing rule
    reads only the rows."""
    (tmp_path / "w").mkdir()
    base = await runtime.create_session({"model": "scripted", **local(tmp_path / "w")},
                                        **ADMIN)
    row = runtime.db.get_harness_session(base["id"])

    def clone(sid, instance, status):
        copy = dict(row)
        copy.update(id=sid, workspace_kind="remote_gpu", instance_id=instance,
                    workspace_root=NFS, status=status)
        runtime.db.create_harness_session(copy)
        return runtime.db.get_harness_session(sid)

    return clone("hs_nfs_a", "inst-A", "idle"), clone("hs_nfs_b", "inst-B", b_status)


async def test_cont1_a_rollback_waits_for_a_session_on_another_instance(
        tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    a, b = await _remote_pair(runtime, tmp_path, b_status="waiting_approval")
    refused = runtime._rollback_refusal(a, include_self=False)
    assert refused == ("session hs_nfs_b on instance inst-B, whose workspace may share "
                       "files with this one, is waiting_approval")
    with pytest.raises(HarnessError) as error:
        runtime._claim_rollback(a, include_self=False)
    assert error.value.status == 409


async def test_cont1_a_run_on_another_instance_waits_for_the_rollback(tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    a, b = await _remote_pair(runtime, tmp_path, b_status="idle")
    claim = runtime._claim_rollback(a, include_self=False)
    try:
        assert runtime._rollback_holder(b) == "hs_nfs_a"
    finally:
        runtime._release_rollback(claim)
    assert runtime._rollback_holder(b) is None


async def test_cont1_a_session_on_another_instance_is_told_what_may_have_changed(
        tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    a, b = await _remote_pair(runtime, tmp_path, b_status="idle")
    runtime._note_sharers(a, "[Workspace rolled back to checkpoint X.]",
                          include_self=False, by=None)
    (note,) = runtime.db.take_harness_inbox("hs_nfs_b")
    assert note["content"] == (
        f"[Your workspace may share files with {NFS} on instance inst-A, the workspace "
        "of session hs_nfs_a: both are on a persistent filesystem path, which every "
        "instance that mounts the same filesystem sees. The file names below are "
        "relative to that folder.] [Workspace rolled back to checkpoint X.]")
