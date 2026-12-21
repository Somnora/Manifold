"""Phase 126 in `manifold-agent`: the approval prompt's "approve for this
session" choice, the line printed when a command then runs unasked, and
`/allows`.

The CLI decides nothing here. It offers the choice only when the backend
put `session_allow` on the card, and it sends one extra field. These tests
run it against the real app with a scripted model, so what is checked is
what the backend really sends and accepts.
"""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from app import agent_cli
from tests.harness_support import Reply, ScriptedModel, build_harness_app, call, isolate_home
from tests.test_agent_cli_v031 import OWNER, _cli


def _recording(cli, answers):
    """Answer the CLI's prompts from `answers`, keeping each prompt asked."""
    asked: list[str] = []
    replies = iter(answers)

    def ask(prompt: str = "") -> str:
        asked.append(prompt)
        return next(replies)
    cli._input = ask
    return asked


def _folder(tmp_path):
    folder = tmp_path / "work" / "proj"
    folder.mkdir(parents=True)
    return folder


def test_approving_for_the_session_stops_the_prompt_for_that_command(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    folder = _folder(tmp_path)
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "touch made.txt"}, id="s1")]),
        Reply(tool_calls=[call("run_shell", {"command": "touch made.txt"}, id="s2")]),
        Reply(content="done"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def run():
        cli, http, out = _cli(application=application)
        asked = _recording(cli, ["s"])           # one answer: a second prompt would raise
        try:
            await cli.open_or_resume_session(
                model="scripted", workspace_root=str(folder), initial_message="make it")
            view = await cli.follow_until_settled(interactive=True)
            run_text = "".join(out)
            del out[:]
            assert await cli.handle_slash_command("/allows") == "continue"
            listed = "".join(out)
            del out[:]
            assert await cli.handle_slash_command("/allows revoke 7") == "continue"
            assert await cli.handle_slash_command("/allows revoke") == "continue"
            bad = "".join(out)
            del out[:]
            assert await cli.handle_slash_command("/allows revoke 1") == "continue"
            assert await cli.handle_slash_command("/allows") == "continue"
            after = "".join(out)
            final = await cli._req("GET", f"/harness/sessions/{cli.session_id}")
        finally:
            await http.aclose()
        return view, asked, run_text, listed, bad, after, final

    with TestClient(application):
        view, asked, run_text, listed, bad, after, final = asyncio.run(run())

    assert view["status"] == "completed"
    assert asked == ["[a]pprove once / [s] approve for this session / [d]eny / [v]iew full: "]
    assert run_text.count("Approval required") == 1
    assert "stops asking for this exact command" in run_text
    assert "including files the agent changed" in run_text
    assert "approved, and allowed for this session (" in run_text
    assert run_text.count("not asked: allowed for this session by owner (/allows") == 1
    assert (folder / "made.txt").exists()

    assert "Commands that run without asking in this session:" in listed
    assert "  1. $ touch made.txt\n" in listed
    assert f"in {view['command_allows'][0]['cwd']} (host, allowed by " in listed
    assert bad.count("usage: /allows") == 2
    assert "revoked: $ touch made.txt asks again from its next run" in after
    assert "No command is allowed for this session" in after
    assert final["command_allows"] == []


def test_a_card_that_does_not_offer_it_keeps_the_old_prompt(tmp_path, monkeypatch):
    """A destructive command: the backend leaves `session_allow` off the
    card, so the prompt has no [s], and typing it anyway allows nothing."""
    isolate_home(monkeypatch, tmp_path)
    folder = _folder(tmp_path)
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "rm -rf build"}, id="s1")]),
        Reply(content="left it"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def run():
        cli, http, out = _cli(application=application)
        asked = _recording(cli, ["s", "d"])
        try:
            await cli.open_or_resume_session(
                model="scripted", workspace_root=str(folder), initial_message="clean up")
            view = await cli.follow_until_settled(interactive=True)
        finally:
            await http.aclose()
        return view, asked, "".join(out)

    with TestClient(application):
        view, asked, printed = asyncio.run(run())
    assert asked == ["[a]pprove / [d]eny / [v]iew full: "] * 2
    assert "stops asking" not in printed
    assert "this command cannot be allowed for the session" in printed
    assert "denied (" in printed
    assert view["command_allows"] == []


def test_describe_allows_says_what_it_was_told_and_nothing_else():
    assert agent_cli.describe_allows({}) == [
        "The backend did not report this session's allowed commands."]
    assert agent_cli.describe_allows({"command_allows": []}) == [
        "No command is allowed for this session."]
    lines = agent_cli.describe_allows({"command_allows": [
        {"id": "allow_1", "command": "pytest -q", "cwd": "/repo", "sandbox": "host",
         "granted_by": "owner"},
        {"id": "allow_2", "command": "npm test", "cwd": "/repo/web", "sandbox": "docker",
         "granted_by": None},
    ]})
    assert lines == [
        "Commands that run without asking in this session:",
        "  1. $ pytest -q",
        "       in /repo (host, allowed by owner)",
        "  2. $ npm test",
        "       in /repo/web (docker)",
        "Take one back with /allows revoke <number>.",
    ]
