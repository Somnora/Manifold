"""A session's limits can be set, raised and taken away at any time (Phase 451).

They could be given at the start, or with a resume over the API. Somebody whose
session stopped at one in the Workbench or in the terminal could not go on.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app import agent_cli
from tests.harness_support import Reply, ScriptedModel, build_harness_app, call, isolate_home
from tests.test_agent_cli_v031 import OWNER, _cli
from tests.test_harness_session_allow import mint, model, owner, settled  # noqa: F401

STEP = {"prompt_tokens": 9800, "completion_tokens": 200, "total_tokens": 10_000}


def looks(times: int) -> list[Reply]:
    """Replies that go on working, 10,000 tokens each."""
    return [Reply(tool_calls=[call("read_file", {"path": f"{n}.txt"}, id=f"c{n}")], usage=STEP)
            for n in range(times)]


def start(client, tmp_path, **more) -> str:
    made = client.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local", "workspace_root": str(tmp_path / "work"),
        "message": "look around", **more})
    assert made.status_code == 201, made.text
    return made.json()["id"]


def limit(client, sid, **limits):
    return client.put(f"/harness/sessions/{sid}/limits", json=limits)


def test_a_session_that_reached_its_limit_goes_on_with_a_higher_one(owner, model, tmp_path):  # noqa: F811
    model.push(*looks(3), Reply(content="done", usage=STEP))
    sid = start(owner, tmp_path, token_budget=15_000)
    stopped = settled(owner, sid, statuses=("paused",))
    assert (stopped["status_reason"], stopped["tokens_used"]) == ("token_budget_reached", 20_000)

    raised = limit(owner, sid, token_budget=25_000)
    assert raised.status_code == 200, raised.text
    assert raised.json() == {"session_id": sid, "token_budget": 25_000, "spend_limit_usd": None}
    assert owner.post(f"/harness/sessions/{sid}/resume", json={}).status_code == 200
    # Held to the new one.
    assert settled(owner, sid, statuses=("paused",))["tokens_used"] == 30_000

    assert limit(owner, sid, token_budget=None).json()["token_budget"] is None
    owner.post(f"/harness/sessions/{sid}/resume", json={})
    assert settled(owner, sid)["status"] == "completed"
    done = [row for row in owner.get("/audit").json()["entries"]
            if row["action"] == "harness_session_limits"]
    assert len(done) == 2


def test_only_what_is_sent_changes(owner, model, tmp_path):  # noqa: F811
    model.push(Reply(content="hi", usage=STEP))
    sid = start(owner, tmp_path, token_budget=5000, spend_limit_usd=2)
    settled(owner, sid)
    assert limit(owner, sid, spend_limit_usd=7.5).json() == {
        "session_id": sid, "token_budget": 5000, "spend_limit_usd": 7.5}
    for wrong in ({}, {"token_budget": 0}, {"spend_limit_usd": -1}, {"tokens": 5}):
        assert limit(owner, sid, **wrong).status_code == 422, wrong
    assert limit(owner, "hs_000000000000", token_budget=5).status_code == 404
    view = owner.get(f"/harness/sessions/{sid}").json()
    assert (view["token_budget"], view["spend_limit_usd"]) == (5000, 7.5)


def test_only_who_controls_the_session_sets_its_limits(owner, model):  # noqa: F811
    alice, bob = mint(owner, "alice", "operator"), mint(owner, "bob", "operator")
    viewer = mint(owner, "eve", "viewer")
    model.push(Reply(content="hi"))
    sid = alice.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "none", "message": "hello"}).json()["id"]
    settled(alice, sid)
    path = f"/harness/sessions/{sid}/limits"
    assert bob.call("PUT", path, json={"token_budget": 9}).status_code == 403
    assert viewer.call("PUT", path, json={"token_budget": 9}).status_code == 403
    assert alice.call("PUT", path, json={"token_budget": 9}).status_code == 200


@pytest.mark.parametrize("typed, sent", [
    ("tokens 500,000", {"token_budget": 500_000}), ("tokens off", {"token_budget": None}),
    ("gpu $5.50", {"spend_limit_usd": 5.5}), ("gpu off", {"spend_limit_usd": None}),
    ("", None), ("tokens", None), ("tokens 0", None), ("tokens -4", None), ("tokens 1.5", None),
    ("gpu nan", None), ("gpu inf", None), ("cpu 4", None)])
def test_what_the_terminal_reads_as_a_limit(typed, sent):
    assert agent_cli.read_limit(typed) == sent


def test_the_terminal_says_how_to_go_on_and_it_works(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    (tmp_path / "work").mkdir()
    application = build_harness_app(
        tmp_path, ScriptedModel([*looks(2), Reply(content="done", usage=STEP)]), api_token=OWNER)

    async def run() -> tuple[dict, str, dict]:
        cli, http, out = _cli(application=application)
        try:
            await cli.open_or_resume_session(
                model="scripted", workspace_root=str(tmp_path / "work"),
                initial_message="look around", limits={"token_budget": 15_000})
            stopped = await cli.follow_until_settled(interactive=False)
            await cli.handle_slash_command("/limit tokens many")
            await cli.handle_slash_command("/limit tokens 90,000")
            await cli._req("POST", f"/harness/sessions/{cli.session_id}/messages",
                           json_body={"content": "go on"})
            return stopped, "".join(out), await cli.follow_until_settled(interactive=False)
        finally:
            await http.aclose()

    with TestClient(application):
        stopped, printed, after = asyncio.run(run())
    assert stopped["status_reason"] == "token_budget_reached"
    assert "/limit tokens <number>" in agent_cli.describe_stop(stopped)
    assert "The token budget of 15,000 set on this session is used up" in agent_cli.describe_stop(stopped)
    assert "usage: /limit tokens 500000" in printed and "budget 90000" in printed
    assert after["status"] == "completed", (after["status_reason"], after["last_error"])


def test_the_options_reach_the_session(monkeypatch):
    given = {}

    async def run_one_shot(self, prompt, **options):
        given.update(options)
        return 0

    monkeypatch.setattr(agent_cli.AgentCLI, "run_one_shot", run_one_shot)
    args = agent_cli.build_parser().parse_args(
        ["-p", "hi", "--token-limit", "9000", "--gpu-limit", "2.5"])
    assert asyncio.run(agent_cli._async_main(args)) == 0
    assert given["limits"] == {"token_budget": 9000, "spend_limit_usd": 2.5}
