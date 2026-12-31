"""A session goes on with another model (Phase 584).

It was bound to the model it began with. Once that one was gone, or too small
for the work, its conversation could not be used any more.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.agent_capsules import export_capsule_markdown, seal_session_capsule
from app.chat_templates import cure_for
from app.gateway_router import RouteError
from app.harness import prompts
from app.harness.runtime import HarnessError
from tests.harness_support import (FakeGateway, Reply, ScriptedModel, build_runtime, call,
                                   new_text, wait_run_end)
from tests.test_harness_session_allow import mint, model, owner, settled  # noqa: F401

ADMIN = {"principal": None, "role": "admin"}
NO_TOOLS = Reply(status=400, error='"auto" tool choice requires --enable-auto-tool-choice and '
                                  '--tool-call-parser to be set')


class Two(FakeGateway):
    """Two models: "small" and "large", each with a server of its own."""

    def __init__(self, **models):
        super().__init__(models["small"])
        self.models = models
        self.gone: set[str] = set()

    async def plan(self, requested, *, affinity=None, principal=None, wake=False):
        if requested in self.gone or requested not in self.models:
            raise RouteError(404, f"no model named {requested}", "model_not_found")
        self.model, self.upstream_model = self.models[requested], requested
        return await super().plan(requested, affinity=affinity, principal=principal)


@pytest.fixture
async def place(tmp_path):
    small, large = ScriptedModel(), ScriptedModel()
    gateway = Two(small=small, large=large)
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("one\n", encoding="utf-8")
    runtime = build_runtime(tmp_path, gateway=gateway)
    small.push(Reply(tool_calls=[call("read_file", {"path": "a.txt"}, id="chatcmpl-tool-1")]),
               Reply(content="It says one."))
    made = await runtime.create_session(
        {"model": "small", "workspace_kind": "local", "workspace_root": str(work),
         "message": "what is in a.txt?"}, **ADMIN)
    await wait_run_end(runtime, made["id"])
    yield runtime, gateway, small, large, made["id"]
    await runtime.stop()
    runtime.db.close()


def sent(server: ScriptedModel) -> dict:
    return server.payloads[-1]


async def test_a_session_whose_model_is_gone_goes_on_with_another(place):
    runtime, gateway, small, large, sid = place
    gateway.gone.add("small")
    await runtime.send_message(sid, "and now?", **ADMIN)
    await wait_run_end(runtime, sid)
    assert runtime.db.get_harness_session(sid)["status"] == "failed"

    answer = await runtime.set_model(sid, "large", **ADMIN)
    assert (answer["model_ref"], answer["previous_model_ref"]) == ("large", "small")
    large.push(Reply(content="Still one."))
    await runtime.resume(sid, **ADMIN)
    await wait_run_end(runtime, sid)
    session = runtime.db.get_harness_session(sid)
    assert (session["status"], session["model_ref"]) == ("completed", "large")
    # It reads everything that was said before.
    texts = json.dumps(sent(large)["messages"])
    for part in ("what is in a.txt?", "chatcmpl-tool-1", "It says one.", "and now?"):
        assert part in texts, part
    events = runtime.db.harness_events_by_kind(sid, ("model_changed",))
    assert [e["data"] for e in events] == [
        {"from": "small", "to": "large", "tool_mode": "native"}]


async def test_the_window_and_the_count_are_the_new_ones(place):
    runtime, _gateway, _small, large, sid = place
    before = runtime.db.get_harness_session(sid)
    answer = await runtime.set_model(sid, "large", context_window=9000, **ADMIN)
    assert (answer["context_window"], answer["context_window_source"]) == (9000, "request")
    after = runtime.db.get_harness_session(sid)
    assert (after["last_prompt_tokens"], after["last_call_epoch"]) == (None, None)
    assert after["prefix_epoch"] == before["prefix_epoch"] + 1
    assert after["tokens_used"] == before["tokens_used"] > 0


async def test_calls_as_text_and_back(place):
    """A model whose server has no tool calling gets the whole conversation in the
    form that it is asked to write, and the next one gets it the other way again."""
    runtime, _gateway, small, large, sid = place
    first = runtime.db.get_harness_session(sid)["system_prompt"]
    await runtime.set_model(sid, "large", tool_mode="fallback", **ADMIN)
    session = runtime.db.get_harness_session(sid)
    tools = json.loads(session["tools_json"])
    assert session["system_prompt"] == first + "\n\n" + prompts.tool_protocol(tools)
    large.push(Reply(content="ok"))
    await runtime.send_message(sid, "go on", **ADMIN)
    await wait_run_end(runtime, sid)
    assert "tools" not in sent(large)
    assert not any(m.get("tool_calls") or m["role"] == "tool" for m in sent(large)["messages"])

    await runtime.set_model(sid, "small", **ADMIN)
    session = runtime.db.get_harness_session(sid)
    assert (session["system_prompt"], session["tool_mode"]) == (first, "native")
    small.push(Reply(content="ok"))
    await runtime.send_message(sid, "go on", **ADMIN)
    await wait_run_end(runtime, sid)
    assert sent(small)["tools"] and any(m.get("tool_calls") for m in sent(small)["messages"])


async def test_a_prompt_of_an_older_version_stays_as_it_is(place):
    runtime, _gateway, _small, _large, sid = place
    runtime.db.update_harness_session(sid, tool_mode="fallback", system_prompt="Older words.")
    answer = await runtime.set_model(sid, "large", **ADMIN)
    assert answer["tool_mode"] == "fallback"
    assert runtime.db.get_harness_session(sid)["system_prompt"] == "Older words."


async def test_the_new_server_may_refuse_tools(place):
    """Known only from its first answer, which came after replies of another model."""
    runtime, _gateway, _small, large, sid = place
    await runtime.set_model(sid, "large", **ADMIN)
    large.push(NO_TOOLS, Reply(content="written"))
    await runtime.send_message(sid, "go on", **ADMIN)
    await wait_run_end(runtime, sid)
    session = runtime.db.get_harness_session(sid)
    assert (session["status"], session["tool_mode"]) == ("completed", "fallback")
    # One that has answered with tools is not asked to do without them.
    large.push(NO_TOOLS)
    runtime.db.update_harness_session(sid, tool_mode="native")
    await runtime.send_message(sid, "and again", **ADMIN)
    await wait_run_end(runtime, sid)
    assert runtime.db.get_harness_session(sid)["status"] == "failed"


async def test_a_smaller_model_gets_a_summary(place):
    runtime, _gateway, small, large, sid = place
    for n in range(6):
        small.push(Reply(content=new_text(10_000, n)))
        await runtime.send_message(sid, f"question {n}", **ADMIN)
        await wait_run_end(runtime, sid)
    await runtime.set_model(sid, "large", context_window=16_000, **ADMIN)
    large.push(Reply(content="Here."))
    await runtime.send_message(sid, "go on", **ADMIN)
    await wait_run_end(runtime, sid)
    assert runtime.db.get_harness_session(sid)["status"] == "completed"
    assert any(t["role"] == "compaction" for t in runtime.db.list_harness_turns(sid))
    # The summary is the new one's work: the old one may be gone.
    assert (len(small.summary_payloads), len(large.summary_payloads)) == (0, 1)


async def test_a_model_that_cannot_answer_changes_nothing(place):
    runtime, _gateway, _small, _large, sid = place
    before = runtime.db.get_harness_session(sid)
    for wrong, status in (("nobody", 409), (" ", 422), ("\ud800", 422)):
        with pytest.raises(HarnessError) as refused:
            await runtime.set_model(sid, wrong, **ADMIN)
        assert refused.value.status == status, wrong
    with pytest.raises(HarnessError):
        await runtime.set_model(sid, "large", tool_mode="loud", **ADMIN)
    assert runtime.db.get_harness_session(sid) == before
    # The one it has is no change either.
    assert (await runtime.set_model(sid, "small", **ADMIN))["model_ref"] == "small"
    assert runtime.db.get_harness_session(sid) == before


async def test_not_while_it_runs(place):
    runtime, gateway, small, _large, sid = place
    plan, seen, go_on = gateway.plan, [], asyncio.Event()

    async def a_run_begins_meanwhile(requested, **more):
        if requested == "large" and not seen:
            seen.append(1)
            small.push(Reply(content="ok", wait_for=go_on))
            await runtime.send_message(sid, "go on", **ADMIN)
        return await plan(requested, **more)

    gateway.plan = a_run_begins_meanwhile
    with pytest.raises(HarnessError) as refused:
        await runtime.set_model(sid, "large", **ADMIN)
    assert (refused.value.status, seen) == (409, [1])
    go_on.set()
    await wait_run_end(runtime, sid)
    assert runtime.db.get_harness_session(sid)["model_ref"] == "small"


async def test_the_deeper_model_becomes_its_own(place):
    runtime, _gateway, _small, _large, sid = place
    await runtime.set_tier_policy(sid, {"deep_model": "large"}, **ADMIN)
    assert (await runtime.set_model(sid, "large", **ADMIN))["deep_model"] is None
    assert runtime.db.get_harness_tier_policy(sid) is None

    await runtime.set_tier_policy(sid, {"deep_model": "small"}, **ADMIN)
    policy = runtime.db.get_harness_tier_policy(sid)
    assert (policy["fast_model"], policy["deep_model"]) == ("large", "small")


async def test_a_fork_and_the_record_know_it(place):
    runtime, _gateway, _small, large, sid = place
    await runtime.set_model(sid, "large", **ADMIN)
    large.push(Reply(content="ok"))
    await runtime.send_message(sid, "go on", **ADMIN)
    await wait_run_end(runtime, sid)
    last = runtime.db.list_harness_turns(sid)[-1]["step_index"]
    fork = (await runtime.fork(sid, last, **ADMIN))["session"]
    assert fork["model_ref"] == "large"
    record = seal_session_capsule(runtime.db, sid)
    changed = record["serving_recipe"]["model_since_step"]
    assert (record["model_ref"], changed) == ("large", last - 2)
    text = export_capsule_markdown(record)
    assert f"since step {changed}. Each step below says which model wrote it." in text
    assert "assistant, by instance:small" in text and "assistant, by instance:large" in text
    assert {s["meta"]["model"] for s in record["trajectory"] if s["role"] == "assistant"} == {
        "instance:small", "instance:large"}


@pytest.mark.parametrize("words", [
    "Tool call IDs should be alphanumeric strings with length 9!",
    "Tool call IDs should be alphanumeric strings with length >= 9!",
    "Tool call id was chatcmpl-tool-1 but must be a-z, A-Z, 0-9, with a length of 9."])
def test_the_ids_of_another_model_are_written_as_mistral_does(words):
    """The words are from the chat templates of Mistral 7B, Nemo and Small, and from
    mistral_common."""
    ask = lambda id: {"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [{"role": "user", "content": "a"},
                {"role": "assistant", "content": "", "tool_calls": [
                    ask("chatcmpl-tool-1"), ask("Ab3dEf9h1")]},
                {"role": "tool", "tool_call_id": "chatcmpl-tool-1", "content": "r"},
                {"role": "tool", "tool_call_id": "Ab3dEf9h1", "content": "s"}]
    out = cure_for(words)(messages)
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert ids == [m["tool_call_id"] for m in out[2:]]
    assert ids[1] == "Ab3dEf9h1" and len(ids[0]) == 9 and ids[0].isalnum()
    assert messages[2]["tool_call_id"] == "chatcmpl-tool-1"         # a copy


def test_over_the_api_and_in_the_terminal(owner, model, tmp_path, capsys):  # noqa: F811
    model.push(Reply(content="hi"))
    alice, bob = mint(owner, "alice", "operator"), mint(owner, "bob", "operator")
    sid = alice.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "none", "message": "hello"}).json()["id"]
    settled(alice, sid)
    path = f"/harness/sessions/{sid}/model"
    assert bob.put(path, json={"model": "n"}).status_code == 403
    assert mint(owner, "eve", "viewer").put(path, json={"model": "n"}).status_code == 403
    for wrong in ({}, {"model": ""}, {"model": "n", "window": 5}):
        assert alice.put(path, json=wrong).status_code == 422, wrong
    said = alice.put(path, json={"model": "n"})
    assert said.status_code == 200, said.text
    assert said.json()["model_ref"] == "n"
    assert alice.get(f"/harness/sessions/{sid}").json()["model_ref"] == "n"
    row = next(r for r in owner.get("/audit").json()["entries"]
               if r["action"] == "harness_session_model")
    assert (row["actor"], json.loads(row["detail"])["to"]) == ("alice", "n")
