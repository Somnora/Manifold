"""Phase 119 gate: the KV prefix-cache invariant, through the runtime.

A session is driven for more than ten model turns of real tool calls on a
temp repository (ScriptedModel plays the model, every request payload is
recorded). The invariant (DESIGN 4):

- messages[0] hashes the same in every request, and `tools` is the same
  frozen list in every request;
- each request's messages are the previous request's messages, then the
  previous assistant reply, then newer turns (nothing earlier is rendered
  differently, reminders included);
- a compaction (forced here by shrinking the context window mid-run)
  starts a new prefix: messages[0] is still identical, and the requests
  after it are again pure extensions of each other.

Run in both tool modes: native (`tools` + tool_calls) and fallback
(<tool_call> text, results merged into user messages).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from app.agent_capsules import seal_session_capsule
from app.harness.context_engine import canonical_json
from app.harness.distill_export import build_dataset_rows
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
)

TOOL_TURNS_BEFORE_COMPACTION = 11
TOOL_TURNS_AFTER_COMPACTION = 3


def _sha(message: dict) -> str:
    return hashlib.sha256(canonical_json(message).encode()).hexdigest()


def _repo_files() -> dict[str, str]:
    files = {"README.md": "# demo\n"}
    for n in range(20):
        files[f"src/f{n:02d}.txt"] = "".join(
            f"file {n:02d} line {i:02d}: the quick brown fox jumps\n" for i in range(30))
    return files


def _fallback_call(name: str, arguments: dict) -> str:
    return ("<tool_call>" + json.dumps({"name": name, "arguments": arguments})
            + "</tool_call>")


def _reply(n: int, tool_mode: str) -> Reply:
    args = {"path": f"src/f{n:02d}.txt"}
    if tool_mode == "fallback":
        return Reply(content=f"Reading file {n}.\n" + _fallback_call("read_file", args))
    return Reply(content=f"Reading file {n}.",
                 tool_calls=[call("read_file", args, id=f"c{n:02d}")])


@pytest.mark.parametrize("tool_mode", ["native", "fallback"])
async def test_prefix_is_stable_across_turns_and_restarts_cleanly_after_compaction(
        tmp_path, monkeypatch, tool_mode):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", _repo_files())
    holder: dict = {}

    def shrink_window_then_call(payload: dict) -> Reply:
        # Request 11 has just been recorded: shrink the window so that the
        # NEXT request is over the compaction threshold.
        tokens = holder["estimate"](payload)
        runtime.db.update_harness_session(holder["sid"],
                                          context_window=int(tokens / 0.78 * 0.98))
        return _reply(TOOL_TURNS_BEFORE_COMPACTION - 1, tool_mode)

    script = [_reply(n, tool_mode) for n in range(TOOL_TURNS_BEFORE_COMPACTION - 1)]
    script.append(shrink_window_then_call)
    script += [_reply(n, tool_mode) for n in range(
        TOOL_TURNS_BEFORE_COMPACTION,
        TOOL_TURNS_BEFORE_COMPACTION + TOOL_TURNS_AFTER_COMPACTION)]
    script.append(Reply(content="All files read."))
    model = ScriptedModel(script)
    runtime = build_runtime(tmp_path, model, keep_recent_turns=2)
    from app.gateway_middleware import estimate_tokens
    holder["estimate"] = estimate_tokens
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo),
             "tool_mode": tool_mode, "context_window": 1_000_000,
             "max_output_tokens": 256},
            principal="owner-admin", role="admin")
        holder["sid"] = sid = view["id"]
        await runtime.send_message(sid, "Read the files one by one.",
                                   principal="owner-admin", role="admin")
        row = await wait_run_end(runtime, sid, timeout=60)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])

        payloads = model.payloads
        total = TOOL_TURNS_BEFORE_COMPACTION + TOOL_TURNS_AFTER_COMPACTION + 1
        assert len(payloads) == total

        # 1. messages[0] and tools never change, compaction or not.
        first_hash = _sha(payloads[0]["messages"][0])
        assert all(_sha(p["messages"][0]) == first_hash for p in payloads)
        assert payloads[0]["messages"][0] == {"role": "system",
                                              "content": row["system_prompt"]}
        if tool_mode == "native":
            tools = canonical_json(payloads[0]["tools"])
            assert tools == row["tools_json"]
            assert all(canonical_json(p["tools"]) == tools for p in payloads)
        else:
            assert all("tools" not in p for p in payloads)

        # 2. Exactly one compaction, before request index 11.
        turns = runtime.db.list_harness_turns(sid)
        compactions = [t for t in turns if t["role"] == "compaction"]
        assert len(compactions) == 1
        compaction_at = TOOL_TURNS_BEFORE_COMPACTION
        assert payloads[compaction_at]["messages"][1]["content"].startswith(
            "<compaction_summary")
        for index in range(compaction_at):
            assert not payloads[index]["messages"][1]["content"].startswith(
                "<compaction_summary")

        # 3. Inside each epoch, request N+1 = request N + N's reply + newer turns.
        def check_extension(before: dict, after: dict, reply_index: int) -> None:
            old, new = before["messages"], after["messages"]
            assert new[:len(old)] == old, f"request {reply_index + 1} rewrote its prefix"
            reply = new[len(old)]
            assert reply["role"] == "assistant"
            if tool_mode == "native":
                assert [c["id"] for c in reply["tool_calls"]] == [f"c{reply_index:02d}"]
            else:
                assert "<tool_call>" in reply["content"] and "read_file" in reply["content"]
            assert len(new) > len(old) + 1   # the tool result follows the reply

        for index in range(compaction_at - 1):
            check_extension(payloads[index], payloads[index + 1], index)
        for index in range(compaction_at, total - 1):
            check_extension(payloads[index], payloads[index + 1], index)

        # 4. Every reminder is attached once and then rendered byte for byte:
        # the newest message of each request ends with its <harness_status>.
        for payload in payloads:
            assert payload["messages"][-1]["content"].rstrip().endswith("</harness_status>")

        # 5. The new epoch was recorded, and the history is still complete.
        assert row["prefix_epoch"] == 1
        assert compactions[0]["meta"]["summary_source"] == "model"
        originals = [t for t in turns if t["role"] == "assistant"
                     and "copied_from_step" not in t["meta"]]
        assert len(originals) == total
        # The kept tail was copied after the summary, not moved.
        copies = [t for t in turns if "copied_from_step" in t["meta"]]
        assert copies, "compaction kept no turn word for word"
        assert all(t["step_index"] > compactions[0]["step_index"] for t in copies)
        # The newest copy got a fresh reminder for the new epoch rather than
        # repeating the stale one of the turn it was copied from.
        if copies[-1]["role"] in ("user", "tool"):
            source = next(t for t in turns
                          if t["step_index"] == copies[-1]["meta"]["copied_from_step"])
            assert copies[-1]["meta"]["reminder"]
            assert copies[-1]["meta"]["reminder"] != source["meta"].get("reminder")

        # 6. Sealed and exported, each reply is there once, with the same
        # instructions and tools in both modes.
        capsule = seal_session_capsule(runtime.db, sid, verification_passed=True)
        assert capsule["metrics"]["turns"] == total
        assert capsule["metrics"]["tool_calls_total"] == total - 1
        (exported,), _, _ = build_dataset_rows(
            [capsule], fmt="openai_messages", sessions={sid: row})
        said = [m for m in exported["messages"] if m["role"] == "assistant"]
        assert [len(m.get("tool_calls", [])) for m in said] == [1] * (total - 1) + [0]
        first = exported["messages"][0]
        assert first["role"] == "system" and "<tool_call>" not in first["content"]
        assert row["system_prompt"].startswith(first["content"])
        assert canonical_json(json.loads(exported["tools"])) == row["tools_json"]
    finally:
        await runtime.stop()
        runtime.db.close()
