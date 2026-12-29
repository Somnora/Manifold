"""Phase 418: a session may give a hard turn to a deeper model. When that model could
not take it, the switch stayed on: the run failed, and so did every message after it.

The names other than the session's own are asked of the real gateway here."""
import asyncio
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent_cli import AgentCLI
from app.gateway_router import RouteError
from tests.harness_support import (FakeGateway, Reply, ScriptedModel, build_harness_app,
                                   call, isolate_home)
from tests.test_local_engines import OWNER, _wait_settled
from tests.test_openai_proxy import serve_model

DEEP = "Qwen/Qwen2.5-72B-Instruct"


class OneModelIsThere(FakeGateway):
    """The scripted model answers to its own name; `deep` (a list of errors, one
    for each request) stands for the deeper one while it is served."""

    real = None
    deep = None

    async def plan(self, requested, **kwargs):
        if requested == "scripted" or (requested == DEEP and self.deep is not None):
            plan = await super().plan(requested, **kwargs)
            plan.how = requested
            return plan
        return await self.real.plan(requested, **kwargs)

    async def chat_stream(self, plan, payload, log=None):
        if plan.how == DEEP and self.deep:
            raise self.deep.pop(0)
        async for event in super().chat_stream(plan, payload, log):
            yield event


@contextmanager
def sessions(tmp_path, monkeypatch, *replies):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel(replies)
    gateway = OneModelIsThere(model, kind="local")
    app = build_harness_app(tmp_path, model, api_token=OWNER, gateway=gateway)
    gateway.real = app.state.gateway
    with TestClient(app, headers={"Authorization": f"Bearer {OWNER}"}) as client:
        client.model, client.gateway = model, gateway
        yield client


def start(client, **more):
    answer = client.post("/harness/sessions", json={"model": "scripted", **more})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def say(client, sid, text="hello"):
    assert client.post(f"/harness/sessions/{sid}/messages",
                       json={"content": text}).status_code == 202
    return _wait_settled(client, sid)


def put(client, sid, **body):
    return client.put(f"/harness/sessions/{sid}/tier-policy", json=body)


def events(client, sid, kind):
    got = client.get(f"/harness/sessions/{sid}/events",
                     params={"stream": "false", "wait_seconds": "0"}).json()["events"]
    return [e["data"] for e in got if e["kind"] == kind]


@pytest.mark.parametrize("name, why", [
    ("cli:claude", "CLI brain"), ("api:claude", "allow_paid")])
def test_a_model_that_can_never_answer_a_session_is_refused(tmp_path, monkeypatch, name, why):
    with sessions(tmp_path, monkeypatch) as client:
        sid = start(client)
        for answer in (put(client, sid, deep_model=name),
                       client.post("/harness/sessions", json={
                           "model": "scripted", "model_tier_policy": {"deep_model": name}})):
            assert answer.status_code == 409 and why in answer.text
        assert client.get(f"/harness/sessions/{sid}/tier-policy").json()["policy"] is None


def test_one_that_is_not_there_yet_can_be_chosen_but_not_for_the_next_turn(
        tmp_path, monkeypatch):
    with sessions(tmp_path, monkeypatch, Reply(content="mine")) as client:
        sid = start(client, model_tier_policy={"deep_model": DEEP})
        answer = put(client, sid, escalate_next_turn=True)
        assert answer.status_code == 409 and "is not available" in answer.text
        assert say(client, sid)["status"] == "completed"
        client.gateway.deep = []                    # its machine is up now
        assert put(client, sid, escalate_next_turn=True).status_code == 200


def test_the_session_goes_on_when_the_deeper_model_is_gone(tmp_path, monkeypatch):
    """Its machine was ended between the switch and the turn, as an idle one is."""
    with sessions(tmp_path, monkeypatch, Reply(content="one"), Reply(content="two")) as client:
        client.gateway.deep = []
        sid = start(client, model_tier_policy={"deep_model": DEEP})
        assert put(client, sid, escalate_next_turn=True).status_code == 200
        client.gateway.deep = None
        view = say(client, sid)
        assert (view["status"], view["last_error"]) == ("completed", None)
        assert view["turns"][-1]["content"] == "one"
        policy = view["tier_policy"]
        assert (policy["next_turn_escalated"], policy["escalations_used"]) == (False, 0)
        [failed] = events(client, sid, "tier_escalation_failed")
        assert failed["deep_model"] == DEEP and failed["message"]
        asked = str(client.model.payloads[-1]["messages"])
        assert f"The deeper model {DEEP} did not take this turn" in asked
        assert say(client, sid)["turns"][-1]["content"] == "two"
        assert len(events(client, sid, "tier_escalation_failed")) == 1


@pytest.mark.parametrize("error", [
    RouteError(400, "maximum context length is 8192 tokens", "context_length_exceeded"),
    RouteError(400, "tools are not supported by this model", "upstream_rejected")])
def test_a_refusal_of_the_deeper_model_changes_nothing_for_the_session(
        tmp_path, monkeypatch, error):
    """It was summarized for the small window of a model that takes one turn, or
    lost its tools. A request that went out counts."""
    with sessions(tmp_path, monkeypatch, Reply(content="mine")) as client:
        client.gateway.deep = [error]
        sid = start(client, model_tier_policy={"deep_model": DEEP})
        assert put(client, sid, escalate_next_turn=True).status_code == 200
        view = say(client, sid)
        assert (view["status"], view["turns"][-1]["content"]) == ("completed", "mine")
        assert view["tool_mode"] == "native" and client.model.summary_payloads == []
        assert view["tier_policy"]["escalations_used"] == 1


def test_the_model_is_told_at_once_that_it_cannot_escalate(tmp_path, monkeypatch):
    with sessions(tmp_path, monkeypatch,
                  Reply(tool_calls=[call("escalate_turn", {"reason": "hard"})]),
                  Reply(content="done alone")) as client:
        sid = start(client, model_tier_policy={"deep_model": DEEP, "require_approval": True})
        view = say(client, sid)
        assert view["status"] == "completed"
        [result] = [t["content"] for t in view["turns"] if t["role"] == "tool"]
        assert "cannot take a turn now" in result and "Nothing was escalated" in result
        assert client.get("/approvals/pending").json()["approvals"] == []


def test_the_next_turn_leaves_the_other_settings_alone(tmp_path, monkeypatch):
    """The Workbench's button and `/model` sent only the switch, and the approval
    that the owner had asked for was gone."""
    with sessions(tmp_path, monkeypatch) as client:
        client.gateway.deep = []
        sid = start(client, model_tier_policy={
            "deep_model": DEEP, "max_escalations": 2, "require_approval": True,
            "auto_escalate_after_failures": 0})
        policy = put(client, sid, escalate_next_turn=True).json()["policy"]
        assert policy["next_turn_escalated"] is True and policy["require_approval"] is True
        assert (policy["max_escalations"], policy["auto_escalate_after_failures"],
                policy["deep_model"]) == (2, 0, DEEP)
        assert put(client, sid, require_approval=False).json()["policy"]["max_escalations"] == 2


def test_the_first_policy_needs_a_model(tmp_path, monkeypatch):
    with sessions(tmp_path, monkeypatch) as client:
        answer = put(client, start(client), escalate_next_turn=True)
        assert answer.status_code == 422 and "deep_model is required" in answer.text


def test_the_terminal_agent_lists_only_what_a_session_can_use(client, mock_model):
    """It offered cli:claude, which every session then failed on."""
    serve_model(client)
    client.app.state.brains._which = lambda name: f"/fake/{name}"
    offered = [b["kind"] for b in client.get("/brains").json()["brains"]]
    assert "cli" in offered and "instance" in offered
    said: list[str] = []

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app),
                                     base_url="http://test") as http:
            await AgentCLI(api_url="http://test", client=http, output_fn=said.append,
                           use_color=False).handle_slash_command("/model")

    asyncio.run(go())
    assert "cli:" not in "".join(said) and "  - Qwen/Qwen2.5-7B-Instruct  [ready" in "".join(said)
