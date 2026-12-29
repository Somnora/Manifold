"""v0.3.1: what `manifold-agent` prints, checked against what the backend
actually sends.

Each test here is a defect found by running the CLI against a live backend
(DECISIONS.md, "v0.3.1: the harness front ends read the fields the backend
sends"). The Phase 122 tests passed over all of them, because they asserted
that some text appeared and never what the text was.

Everything runs against mocks: no network, no spend.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import agent_cli
from app.db import Database
from app.harness.events import EventHub
from app.harness.persistence import HarnessStore
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    isolate_home,
    make_git_repo,
)

OWNER = "owner-token-v031"
BACKEND_ROOT = Path(__file__).resolve().parent.parent


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _cli(handler=None, *, application=None, inputs=None, token: str = OWNER):
    """An AgentCLI over a scripted transport (`handler`) or the real app."""
    out: list[str] = []
    answers = iter(inputs or [])
    transport = (httpx.ASGITransport(app=application) if application is not None
                 else httpx.MockTransport(handler))
    http = httpx.AsyncClient(
        transport=transport, base_url="http://test",
        headers={"Authorization": f"Bearer {token}"} if token else {})
    cli = agent_cli.AgentCLI(
        api_url="http://test", token=token, client=http,
        input_fn=lambda prompt="": next(answers), output_fn=out.append,
        use_color=False, use_sse=False)
    return cli, http, out


def _feed(cli, db: Database, cursor: int, session_id: str = "hs_a") -> int:
    """Render every event after `cursor`, as a reader of the feed would."""
    for event in db.harness_events_after(session_id, cursor):
        cursor = event["id"]
        cli._render_event(event)
    return cursor


# -- the reply text ---------------------------------------------------------------


def test_the_end_of_a_reply_deleted_from_the_feed_is_still_printed(db):
    """The backend deletes a turn's delta rows the moment the turn is saved.
    A reader that has seen only the first delta gets the rest from the
    assistant_turn event, and must print it. It used to print nothing more:
    every reply in the terminal stopped at its first few words."""
    clock = FakeClock()
    hub = EventHub(HarnessStore(db), clock=clock)
    cli, http, out = _cli(lambda request: httpx.Response(404))

    hub.delta("hs_a", "text_delta", "The answer")           # written at once
    cursor = _feed(cli, db, 0)
    assert "".join(out) == "The answer"

    clock.now = 0.01
    hub.delta("hs_a", "text_delta", " is 42.")               # held for coalescing
    hub.publish("hs_a", "assistant_turn", {"content": "The answer is 42."})
    hub.end_turn("hs_a")                                     # the delta rows are gone
    kinds = [e["kind"] for e in db.harness_events_after("hs_a", cursor)]
    assert kinds == ["assistant_turn"], "the reader never receives the second delta"

    _feed(cli, db, cursor)
    assert "".join(out) == "The answer is 42.\n"
    asyncio.run(http.aclose())


def test_a_model_that_gives_no_answer_is_named(db):
    """The reply starts again after it (Phase 277), on a line of its own."""
    hub = EventHub(HarnessStore(db), clock=FakeClock())
    cli, http, out = _cli(lambda request: httpx.Response(404))
    hub.delta("hs_a", "text_delta", "The ans")
    hub.publish("hs_a", "model_retry", {"attempt": 1, "wait_seconds": 5.0,
                                        "code": "upstream_error", "message": "no network"})
    hub.publish("hs_a", "assistant_turn", {"content": "The answer is 42."})
    _feed(cli, db, 0)
    said, note, answer = "".join(out).strip().split("\n")
    assert (said, answer) == ("The ans", "The answer is 42.")
    assert "asked again in 5s: no network" in note
    asyncio.run(http.aclose())


def test_a_reply_read_only_after_it_was_saved_is_printed_once(db):
    hub = EventHub(HarnessStore(db), clock=FakeClock())
    cli, http, out = _cli(lambda request: httpx.Response(404))
    hub.delta("hs_a", "text_delta", "All of it.")
    hub.publish("hs_a", "assistant_turn", {"content": "All of it."})
    hub.end_turn("hs_a")
    _feed(cli, db, 0)
    assert "".join(out) == "All of it.\n"
    asyncio.run(http.aclose())


@pytest.mark.parametrize("shown, content, rest", [
    ("", "whole reply", "whole reply"),
    ("whole", "whole reply", " reply"),
    ("whole reply", "whole reply", ""),
    ("anything", None, ""),
    # The saved reply has a leading echoed status block removed (runtime.py).
    ("<harness_status>step 2</harness_status>\n\nDone", "Done with it.", " with it."),
    ("<harness_status>step 2</harness_status>\n", "Done with it.", "Done with it."),
    # and one at its end
    ("Done with it.\n\n<harness_status>\nstep 3\n</harness_status>\n", "Done with it.", ""),
    # The backend took a thought off its front (Phase 377).
    ("Look first.\n</think>\n\nDone with it.\n", "Done with it.", ""),
    # Nothing lines up (a retried request streamed other text first): the
    # whole saved reply, on its own line. Shown twice beats never shown.
    ("first try, abandon", "second try", "\nsecond try"),
    ("<harness_status>step", "Done with it.", "\nDone with it."),
])
def test_unshown_reply_text(shown, content, rest):
    assert agent_cli.unshown_reply_text(shown, content) == rest


# -- tool lines ---------------------------------------------------------------------


def test_a_tool_line_shows_the_command_and_is_printed_once_per_call():
    """tool_started carries the call under `arguments`, and a call that
    starts a process is announced a second time with its process id."""
    out: list[str] = []
    ui = agent_cli.Renderer(output_fn=out.append, use_color=False)
    started = {"call_id": "c1", "name": "run_shell",
               "arguments": {"command": "python3 -m pytest -q", "timeout_seconds": 60}}
    ui.tool_started("run_shell", started)
    ui.tool_started("run_shell", {**started, "pid": 4242, "process_started": True})
    assert out == ["-> tool: run_shell  python3 -m pytest -q\n"]

    ui.tool_result("run_shell", True, "3 passed", call_id="c1")
    ui.tool_started("run_shell", started)          # the id is free again
    assert "".join(out).count("-> tool: run_shell") == 2


@pytest.mark.parametrize("arguments, summary", [
    ({"path": "src/app.py", "old_text": "a", "new_text": "b"}, "src/app.py"),
    ({"pattern": "TODO", "path": "src"}, "src"),
    ({"limit": 5, "all": True}, '{"all": true, "limit": 5}'),
    ('{"command": "ls"', '{"command": "ls"'),       # arguments that did not parse
    ({}, ""),
    (None, ""),
])
def test_summarize_arguments(arguments, summary):
    assert agent_cli.summarize_arguments(arguments) == summary


# -- the approval card --------------------------------------------------------------


def test_the_approval_prompt_shows_the_command_and_where_it_runs(tmp_path, monkeypatch):
    """What will run is under args.preview. The prompt used to look for it
    in args and, not finding it, print the card's JSON cut at 140
    characters, usually before the command."""
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"app.py": "x = 1\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "touch made_by_agent.txt"}, id="s1")]),
        Reply(content="done"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def run() -> str:
        cli, http, out = _cli(application=application, inputs=["a"])
        try:
            await cli.open_or_resume_session(
                model="scripted", workspace_root=str(repo), initial_message="make it")
            view = await cli.follow_until_settled(interactive=True)
        finally:
            await http.aclose()
        assert view["status"] == "completed"
        return "".join(out)

    with TestClient(application):
        rendered = asyncio.run(run())
    card = rendered[rendered.index("Approval required"):rendered.index("approved (")]
    assert "Approval required (shell_mutating) for run_shell:" in card
    assert "    $ touch made_by_agent.txt\n" in card
    assert f"cwd: {repo}" in card
    assert "sandbox: host" in card
    assert "auto-denies at: " in card
    assert '{"' not in card, "no raw JSON in the prompt"
    # And the tool line that follows the approval names the command too.
    assert "-> tool: run_shell  touch made_by_agent.txt" in rendered
    assert rendered.count("-> tool: run_shell") == 1


def test_describe_approval_for_each_kind_of_card():
    file_card = {"action": "file_write", "args": {
        "tool": "edit_file", "expires_at": "2026-12-20T10:00:00+00:00",
        "preview": {"path": "src/app.py", "replacements": 2,
                    "diff": "--- a/src/app.py\n+++ b/src/app.py\n-x\n+y\n",
                    "checkpoint": "available"}}}
    headline, details, diff = agent_cli.describe_approval(file_card)
    assert headline == "path: src/app.py"
    assert details == ["replacements: 2", "checkpoint: available",
                       "auto-denies at: 2026-12-20T10:00:00+00:00"]
    assert diff.startswith("--- a/src/app.py")

    gpu_card = {"action": "gpu_spend", "args": {"tool": "manifold_ops", "preview": {
        "op": "launch_gpu", "instance_type": "gpu_1x_a10", "region": "us-west-1"}}}
    headline, details, diff = agent_cli.describe_approval(gpu_card)
    assert headline == "op: launch_gpu"
    # No hourly rate on the card: none is shown, and none is made up.
    assert details == ["instance_type: gpu_1x_a10", "region: us-west-1"]
    assert diff is None

    mcp_card = {"action": "external_mcp_write", "args": {"tool": "mcp__notes__add", "preview": {
        "server": "notes", "tool": "add", "arguments": {"text": "hi"}}}}
    headline, details, _ = agent_cli.describe_approval(mcp_card)
    assert headline == "MCP notes / add"
    assert details == ['arguments: {"text": "hi"}']

    long_command = "echo " + "x" * 5000
    headline, _, _ = agent_cli.describe_approval(
        {"args": {"preview": {"command": long_command}}})
    assert headline.startswith("$ echo xxx")
    assert "more characters; view the full card before deciding" in headline

    # An Autopilot card keeps its arguments in args itself.
    headline, details, _ = agent_cli.describe_approval(
        {"action": "launch_gpu", "args": {"instance_type": "gpu_1x_a10"}})
    assert headline == '{"instance_type": "gpu_1x_a10"}'
    assert details == []


# -- which model, and why not -------------------------------------------------------


def _pick(handler):
    async def run():
        cli, http, _ = _cli(handler)
        try:
            return await cli.pick_default_model()
        finally:
            await http.aclose()
    return asyncio.run(run())


def test_a_backend_that_is_down_is_not_reported_as_no_model():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(refuse)
    assert caught.value.status == 0
    assert "cannot reach Manifold backend at http://test" in caught.value.detail
    assert "No model is ready" not in caught.value.detail


def test_a_refused_token_is_not_reported_as_no_model():
    detail = "Missing or invalid API token. Send 'Authorization: Bearer <token>'"
    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(lambda request: httpx.Response(401, json={"detail": detail}))
    assert (caught.value.status, caught.value.detail) == (401, detail)

    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(lambda request: httpx.Response(403, json={"detail": "role too low"}))
    assert caught.value.status == 403


def test_two_unreadable_lists_report_the_failure_not_no_model():
    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(lambda request: httpx.Response(500, json={"detail": "database is locked"}))
    assert (caught.value.status, caught.value.detail) == (500, "database is locked")


def test_the_default_model_is_never_a_cli_brain_or_a_paid_api():
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": []})
        return httpx.Response(200, json={"brains": [
            {"ref": "cli:claude", "ready": True},
            {"ref": "api:anthropic", "ready": True},
            {"ref": "local:ollama/loading:1b", "ready": False},
            {"ref": "local:ollama/qwen3:8b", "ready": True},
        ]})

    assert _pick(serve) == "local:ollama/qwen3:8b"


def _listed(*brains):
    """A paid API behind an alias, as the switch under Settings makes it."""
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "claude", "owned_by": "manifold:alias", "paid_api": True}]})
        return httpx.Response(200, json={"brains": [
            {"ref": ref, "kind": "local", "ready": True} for ref in brains]})
    return serve


def test_an_alias_that_can_use_a_paid_api_is_never_picked_either():
    """It is on /v1/models, which was asked first (Phase 454)."""
    assert _pick(_listed("local:ollama/qwen3:8b")) == "local:ollama/qwen3:8b"
    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(_listed())
    assert "paid API: claude." in caught.value.detail
    assert "`--model claude`" in caught.value.detail


def test_the_model_list_names_the_aliases():
    async def run():
        cli, http, out = _cli(_listed("local:ollama/qwen3:8b"))
        async with http:
            await cli.handle_slash_command("/model")
        return "\n".join(out)
    said = asyncio.run(run())
    assert "- local:ollama/qwen3:8b  [ready]" in said
    assert "- claude  [alias, can use a paid API]" in said


def test_no_model_at_all_says_how_to_get_one():
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": []})
        return httpx.Response(200, json={"brains": [{"ref": "cli:claude", "ready": True}]})

    with pytest.raises(agent_cli.CliHttpError) as caught:
        _pick(serve)
    assert caught.value.status == 404
    assert caught.value.detail.startswith("No model is ready.")
    assert "POST /" not in caught.value.detail, "a route is not something a person can do"


# -- where the token is --------------------------------------------------------------


def test_the_cli_reads_the_data_dir_variable_the_backend_reads(tmp_path, monkeypatch):
    """It read MANIFOLD_DATA_ROOT, a name nothing else uses, so a backend
    started with MANIFOLD_DATA_DIR was probed with some other folder's token."""
    monkeypatch.setenv("MANIFOLD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("MANIFOLD_API_TOKEN", raising=False)
    # The named folder and no other: another installation's token is not ours.
    assert agent_cli._candidate_env_files() == [tmp_path / "data" / ".env"]
    assert agent_cli.discover_token() == ""

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / ".env").write_text("MANIFOLD_API_TOKEN=tok-in-data-dir\n")
    assert agent_cli.discover_token() == "tok-in-data-dir"

    # The CLI may not import app.config, so the shared name is checked here.
    config_source = (BACKEND_ROOT / "app" / "config.py").read_text(encoding="utf-8")
    assert 'os.environ.get("MANIFOLD_DATA_DIR")' in config_source
    assert "MANIFOLD_DATA_ROOT" not in (BACKEND_ROOT / "app" / "agent_cli.py").read_text(
        encoding="utf-8")


def test_without_the_variable_the_usual_folders_are_searched(monkeypatch):
    monkeypatch.delenv("MANIFOLD_DATA_DIR", raising=False)
    files = agent_cli._candidate_env_files()
    assert files[-1] == Path.cwd() / ".env"
    assert BACKEND_ROOT.parent / ".env" in files


# -- /cost, /compact and the footer --------------------------------------------------


def test_context_and_token_lines_never_print_a_missing_value():
    known = {"tokens": 1200, "exact": True, "window": 8000, "window_source": "server",
             "effective_window": 8000, "percent": 15.0}
    assert agent_cli.describe_context(known) == "Context: 1200 of 8000 tokens (15.0% used)."

    # The model server reported no window: an assumption, said as one.
    assumed = {"tokens": 1200, "exact": False, "window": None,
               "window_source": "config_default", "effective_window": 32768, "percent": None}
    assert agent_cli.describe_context(assumed) == (
        "Context: about 1200 tokens. The model server did not report its window; "
        "Manifold assumes 32768 tokens.")
    assert agent_cli.describe_context({}) == "Context: not measured yet."

    assert agent_cli.describe_tokens(
        {"tokens_used": 5300, "tokens_estimated": 0, "token_budget": 20000}
    ) == "Session tokens: 5300; budget 20000."
    assert agent_cli.describe_tokens(
        {"tokens_used": 5300, "tokens_estimated": 1, "token_budget": None, "spend_usd": 0.5}
    ) == ("Session tokens: 5300 (partly estimated: a model call reported no usage); "
          "no token budget; GPU spend $0.500.")

    out: list[str] = []
    ui = agent_cli.Renderer(output_fn=out.append, use_color=False)
    ui.status_footer({"model_ref": "local:ollama/qwen3:8b", "context": assumed})
    assert "ctx: 1200 tok" in out[0] and "%" not in out[0]


def test_cost_and_compact_read_fields_the_session_view_has(tmp_path, monkeypatch):
    """/cost read total_input_tokens and total_output_tokens, which the
    backend has never sent, and printed "in=None out=None"."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(
        tmp_path, ScriptedModel([Reply(content="hello there")]), api_token=OWNER)

    async def run() -> tuple[dict, str]:
        cli, http, out = _cli(application=application)
        try:
            await cli.open_or_resume_session(
                model="scripted", no_workspace=True, initial_message="hi")
            view = await cli.follow_until_settled(interactive=False)
            del out[:]
            assert await cli.handle_slash_command("/cost") == "continue"
            assert await cli.handle_slash_command("/compact") == "continue"
        finally:
            await http.aclose()
        return view, "".join(out)

    with TestClient(application):
        view, printed = asyncio.run(run())
    assert view["status"] == "completed"
    assert "total_input_tokens" not in view and "total_output_tokens" not in view
    assert view["tokens_used"] > 0
    assert f"Session tokens: {view['tokens_used']}" in printed
    assert "Context: " in printed
    assert "None" not in printed


def test_cost_reads_the_spend_route_that_exists(tmp_path, monkeypatch):
    """/cost asked GET /spend, which is not a route, and dropped the 404."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, ScriptedModel([Reply(content="ok")]),
                                    api_token=OWNER)
    paths = {route.path for route in application.routes}
    assert "/spend/summary" in paths and "/spend" not in paths

    async def run() -> str:
        cli, http, out = _cli(application=application)
        try:
            await cli.open_or_resume_session(
                model="scripted", no_workspace=True, initial_message="hi")
            await cli.follow_until_settled(interactive=False)
            del out[:]
            await cli.handle_slash_command("/cost")
        finally:
            await http.aclose()
        return "".join(out)

    with TestClient(application):
        printed = asyncio.run(run())
    assert "Account GPU spend: today $0.00, month to date $0.00, running now $0.00/hr." in printed


def test_describe_account_spend_leaves_out_what_it_was_not_told():
    assert agent_cli.describe_account_spend({"today_usd": 1.5}) == (
        "Account GPU spend: today $1.50.")
    assert agent_cli.describe_account_spend({}) == "Account GPU spend: not reported."
    assert agent_cli.describe_account_spend(
        {"today_usd": 0.0, "month_to_date_usd": 12.0, "live_burn_usd_per_hour": 0.75,
         "rate_unknown_count": 2}
    ) == ("Account GPU spend: today $0.00, month to date $12.00, running now $0.75/hr. "
          "2 launch(es) with no known rate are not in these amounts.")


def test_resuming_a_session_that_waits_for_approval_shows_the_card_first(tmp_path, monkeypatch):
    """A headless run that stops at an approval says to resume interactively.
    The resumed REPL went straight to its prompt, so the next line typed was
    sent to the model while the approval ran out."""
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"app.py": "x = 1\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "touch after_resume.txt"}, id="s1")]),
        Reply(content="made the file"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def run() -> str:
        first, http1, _ = _cli(application=application)
        try:
            await first.open_or_resume_session(
                model="scripted", workspace_root=str(repo), initial_message="make it")
            waiting = await first.follow_until_settled(interactive=False)
        finally:
            await http1.aclose()
        assert waiting["status"] == "waiting_approval"
        assert not (repo / "after_resume.txt").exists()

        # The only two lines typed: approve the card, then leave.
        second, http2, out = _cli(application=application, inputs=["a", "/exit"])
        try:
            assert await second.run_repl(resume_id=waiting["id"]) == 0
        finally:
            await http2.aclose()
        return "".join(out)

    with TestClient(application):
        printed = asyncio.run(run())
    assert (repo / "after_resume.txt").is_file()
    assert "    $ touch after_resume.txt\n" in printed
    assert printed.index("Approval required") < printed.index("made the file")
    # "a" answered the card; it was never sent to the model as a message.
    assert len(model.payloads) == 2


def test_the_cli_source_names_no_field_the_view_lacks():
    source = (BACKEND_ROOT / "app" / "agent_cli.py").read_text(encoding="utf-8")
    for missing in ("total_input_tokens", "total_output_tokens"):
        assert missing not in source


# -- why a run stopped (Phase 127) ----------------------------------------------


@pytest.mark.parametrize("view, expected", [
    ({"status": "completed"}, None),
    ({"status": "paused", "status_reason": "interrupted_by_user"}, None),
    ({"status": "paused", "status_reason": "step_limit_reached"},
     "Paused: it reached the most model calls one run may make. Send a message to go on."),
    ({"status": "paused", "status_reason": "repeated_failure",
      "last_error": "The model sent the same run_shell call 6 times and it failed every "
                    "time, with nothing changed in between."},
     "Paused: The model sent the same run_shell call 6 times and it failed every time, "
     "with nothing changed in between. Say what to try instead."),
    # A stop that explains itself elsewhere never shows an older run's error.
    ({"status": "paused", "status_reason": "step_limit_reached", "last_error": "old news"},
     "Paused: it reached the most model calls one run may make. Send a message to go on."),
    ({"status": "paused", "status_reason": "access_revoked", "last_error": None},
     "Paused: the backend gave no details. An admin has to restore that access before it "
     "can go on, or fork the session when the key that created it was revoked."),
    # A reason a newer backend adds is shown as it is, never hidden.
    ({"status": "paused", "status_reason": "some_new_reason"}, "Paused: some_new_reason."),
    ({"status": "paused", "status_reason": None}, "Paused: the backend gave no reason."),
])
def test_a_stopped_run_says_why_in_the_terminal(view, expected):
    assert agent_cli.describe_stop(view) == expected
    lines: list[str] = []
    ui = agent_cli.Renderer(output_fn=lines.append, use_color=False)
    ui.status_footer({"model_ref": "local:ollama/qwen3:8b", **view})
    assert (len(lines) == 2) is (expected is not None)
    if expected:
        assert expected in lines[1]


def test_a_stuck_run_is_explained_by_the_real_backends_answer(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    failing = Reply(tool_calls=[call("read_file", {"path": "missing.txt"})])
    application = build_harness_app(tmp_path, ScriptedModel([failing] * 10), api_token=OWNER)

    async def run() -> tuple[int, str]:
        cli, http, out = _cli(application=application)
        try:
            code = await cli.run_one_shot("go", model="scripted",
                                          workspace_root=str(tmp_path / "work"))
        finally:
            await http.aclose()
        return code, "".join(out)

    with TestClient(application):
        code, printed = asyncio.run(run())
    assert code == 130
    assert ("Note: Paused: The model sent the same read_file call 6 times and it failed "
            "every time, with nothing changed in between. Say what to try instead."
            ) in printed


def test_the_terminal_says_what_a_run_really_did(tmp_path, monkeypatch):
    """Phase 185: beside the model's answer, not in place of it."""
    isolate_home(monkeypatch, tmp_path)
    (tmp_path / "work").mkdir(exist_ok=True)
    wrong = Reply(tool_calls=[call("edit_file", {
        "path": "calc.py", "old_text": "not there", "new_text": "x"})])
    application = build_harness_app(
        tmp_path, ScriptedModel([wrong, Reply(content="I changed calc.py.")]),
        api_token=OWNER)

    async def run() -> tuple[int, str]:
        cli, http, out = _cli(application=application)
        try:
            code = await cli.run_one_shot("go", model="scripted",
                                          workspace_root=str(tmp_path / "work"))
        finally:
            await http.aclose()
        return code, "".join(out)

    with TestClient(application):
        code, printed = asyncio.run(run())
    assert code == 0 and "I changed calc.py." in printed
    assert ("Note: What this run did: Wrote no file. The last edit of calc.py failed. "
            "Ran no command.") in printed


def test_every_reason_a_session_pauses_with_is_worded():
    """The runtime's own list of pauses, read from its source: a reason
    added there without words here would reach a person as an identifier."""
    import re
    from pathlib import Path
    source = (Path(agent_cli.__file__).parent / "harness" / "runtime.py").read_text()
    reasons = set(re.findall(r'_pause\([^)]*?"([a-z_]+)"', source))
    assert {"repeated_failure", "step_limit_reached", "context_exhausted"} <= reasons
    dashboard = (Path(agent_cli.__file__).parents[2] / "dashboard/lib/sessionStatus.ts").read_text()
    for reason in reasons - {"interrupted_by_user"}:
        assert reason in agent_cli.STOP_TEXT, reason
        assert f"  {reason}: {{" in dashboard, reason
