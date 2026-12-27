"""Phase 122: `manifold-agent` thin-client CLI, one-command client configs,
WS /local/terminal dual-protocol env injection, and `manifold-doctor` gateway checks.

All tests run 100% offline against mocks (zero live spend, zero network).
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import re
import shlex
import sys
import time
import tomllib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import agent_cli, client_configs, doctor
from app.brains import BrainInfo, BrainRegistry
from app.gateway_router import Gateway
from app.sidecar_client import MockSidecarClient
from tests.conftest import local_terminal
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    isolate_home,
    make_git_repo,
)
from tests.test_auto_manage import _app, _fast
from tests.test_reconcile import launch_connected

OWNER = "owner-token-phase-122"
BACKEND_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# 1. Strict thin-client AST boundary & pyproject registration
# ==============================================================================


def test_agent_cli_has_zero_backend_internal_imports():
    """AST-enforced hard rule: agent_cli.py talks ONLY over HTTP/SSE and
    imports nothing from app.* (no orchestrator, db, providers, config)."""
    src = (BACKEND_ROOT / "app" / "agent_cli.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_roots = {
        "app", "orchestrator", "db", "providers", "lambda_api",
        "connections", "dispatcher", "config", "gateway_router", "harness",
    }
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_roots:
                    offenders.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                offenders.append(f"relative import level={node.level} module={node.module}")
            elif node.module and node.module.split(".")[0] in forbidden_roots:
                offenders.append(f"from {node.module} import ...")
    assert offenders == [], f"agent_cli.py broke the thin-client boundary: {offenders}"


def test_pyproject_registers_manifold_agent_entrypoint():
    data = tomllib.loads((BACKEND_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts.get("manifold-agent") == "app.agent_cli:main"


# ==============================================================================
# 2. Discovery, SSE parser, and ANSI renderer unit tests
# ==============================================================================


def test_discover_api_url_and_token_priority(tmp_path, monkeypatch):
    crumb = tmp_path / "manifold.json"
    crumb.write_text(json.dumps({"api_url": "http://127.0.0.1:9123"}))
    monkeypatch.delenv("MANIFOLD_API_URL", raising=False)
    monkeypatch.delenv("MANIFOLD_PORT", raising=False)

    assert agent_cli.discover_api_url("http://127.0.0.1:7777/", breadcrumb_path=crumb) == "http://127.0.0.1:7777"
    assert agent_cli.discover_api_url(None, breadcrumb_path=crumb) == "http://127.0.0.1:9123"
    monkeypatch.setenv("MANIFOLD_API_URL", "http://127.0.0.1:8888/")
    assert agent_cli.discover_api_url(None, breadcrumb_path=crumb) == "http://127.0.0.1:8888"

    env_file = tmp_path / ".env"
    env_file.write_text("MANIFOLD_API_TOKEN=tok-from-file\n")
    monkeypatch.delenv("MANIFOLD_API_TOKEN", raising=False)
    assert agent_cli.discover_token(env_files=[env_file]) == "tok-from-file"
    monkeypatch.setenv("MANIFOLD_API_TOKEN", "tok-from-env")
    assert agent_cli.discover_token(env_files=[env_file]) == "tok-from-env"


def test_parse_sse_blocks_handles_comments_ids_and_bad_json():
    raw_lines = [
        ": keep-alive\n",
        "\n",
        "id: 1\n",
        'data: {"kind": "text_delta", "data": {"text": "hi"}}\n',
        "\n",
        "id: 2\n",
        "data: {not-valid-json\n",
        "\n",
        "id: 3\n",
        'data: {"kind": "session_status", "data": {"status": "completed"}}\n',
        "\n",
    ]
    events = list(agent_cli.parse_sse_blocks(iter(raw_lines)))
    assert len(events) == 2
    assert events[0] == (1, {"kind": "text_delta", "data": {"text": "hi"}})
    assert events[1] == (3, {"kind": "session_status", "data": {"status": "completed"}})


# ==============================================================================
# 3. GET /gateway/client-config for all 6 clients + ZERO secret leakage
# ==============================================================================


def test_client_config_all_six_clients_and_zero_secret_leakage(tmp_path):
    proxy_secret = "proxy-super-secret-value-999"
    api_secret = "api-super-secret-value-888"
    settings = dataclasses.replace(
        _fast(tmp_path), proxy_api_key=proxy_secret, api_token=api_secret
    )
    application, _ = _app(settings, sidecar=MockSidecarClient(unpersisted=[]))

    with TestClient(application, headers={"Authorization": f"Bearer {api_secret}"}) as client:
        # Mint a viewer principal to confirm RBAC viewer access.
        viewer_tok = client.post(
            "/principals", json={"name": "v1", "role": "viewer"}
        ).json()["token"]

        for cname in client_configs.SUPPORTED_CLIENTS:
            resp = client.get(
                "/gateway/client-config",
                params={"client": cname, "model": "Qwen/Qwen3-32B"},
                headers={"Authorization": f"Bearer {viewer_tok}"},
            )
            assert resp.status_code == 200, (cname, resp.text)
            body = resp.json()
            assert body["client"] == cname
            assert body["model"] == "Qwen/Qwen3-32B"
            assert body["auth_mode"] == "proxy_key"
            dumped = json.dumps(body)
            # Hard rule: raw secrets NEVER appear anywhere in the response.
            assert proxy_secret not in dumped
            assert api_secret not in dumped
            assert ("MANIFOLD_PROXY_KEY" in dumped) == (cname != "cursor")

            if cname == "claude-code":
                assert body["protocol"] == "anthropic_messages"
                # Anthropic base URL MUST omit /v1!
                assert body["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
                assert body["env"]["ANTHROPIC_MODEL"] == "Qwen/Qwen3-32B"
                assert body["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
                assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1" in body["command"]
                assert "claude" in body["command"]
                # Its side jobs and helpers ask for these three.
                for size in ("HAIKU", "SONNET", "OPUS"):
                    assert body["env"][f"ANTHROPIC_DEFAULT_{size}_MODEL"] == (
                        "Qwen/Qwen3-32B")
            elif cname == "codex":
                # Not OPENAI_BASE_URL: Codex does not read it, and what was
                # written went to OpenAI (Phase 220).
                assert "OPENAI_BASE_URL" not in body["command"]
                words = shlex.split(body["command"])
                assert words[:3] == ["codex", "-c", "model_provider=manifold"]
                assert words[-2:] == ["-m", "Qwen/Qwen3-32B"]
                provider = {"name": "Manifold", "base_url": "http://127.0.0.1:8000/v1",
                            "env_key": "MANIFOLD_PROXY_KEY", "wire_api": "responses"}
                assert tomllib.loads(words[4]) == {
                    "model_providers": {"manifold": provider}}
                assert tomllib.loads(body["config_snippet"]) == {
                    "model": "Qwen/Qwen3-32B", "model_provider": "manifold",
                    "model_providers": {"manifold": provider}}
            elif cname == "opencode":
                name, value = shlex.split(body["command"])[0].split("=", 1)
                assert name == "OPENCODE_CONFIG_CONTENT"
                assert json.loads(value) == json.loads(body["config_snippet"])
                assert json.loads(value)["model"] == "manifold/Qwen/Qwen3-32B"
            elif cname == "aider":
                assert "aider --model openai/Qwen/Qwen3-32B" in body["command"]
            elif cname == "cursor":
                # Its requests go through its own servers: no command works.
                assert body["command"] == "" and body["config_snippet"] is None
                assert "cannot reach" in body["notes"][0]
            elif cname == "curl":
                assert "/v1/chat/completions" in body["command"]
                assert "/v1/messages" in body["extra_commands"]["anthropic_messages"]

        # Unknown client -> 422.
        bad = client.get("/gateway/client-config", params={"client": "nonexistent"})
        assert bad.status_code == 422


@pytest.mark.parametrize("client", ["claude-code", "codex", "opencode"])
def test_a_client_is_told_the_window_when_it_is_known(client):
    """Without it Claude Code takes a small model for one with 1M tokens."""
    def told(window):
        made = client_configs.generate_client_config(
            client, base_url="http://127.0.0.1:8000", model="m", context_tokens=window)
        return made["command"], json.dumps(made)

    assert "40960" in told(40960)[0]
    command, everything = told(None)
    assert not re.search("MAX_CONTEXT_TOKENS=|model_context_window|limit", command)
    assert ("does not know this model's context window" in everything) == (
        client == "claude-code")


def test_a_model_of_this_computer_is_offered_by_the_name_that_answers(
        tmp_path, monkeypatch):
    """/v1/models leaves those out, and the answer was "no model is ready"."""
    async def known(self):
        return [BrainInfo(ref="local:ollama/qwen3:8b", kind="local", label="",
                          model="qwen3:8b", context_length=40960)]

    monkeypatch.setattr(BrainRegistry, "list_brains", known)
    application, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(application) as client:
        body = client.get("/gateway/client-config", params={"client": "codex"}).json()
    assert body["model"] == "local:ollama/qwen3:8b"
    assert "model_context_window=40960" in body["command"]


def test_client_config_open_mode_uses_unused_placeholder(tmp_path, monkeypatch):
    settings = dataclasses.replace(_fast(tmp_path), proxy_api_key="", api_token="")
    application, _ = _app(settings, sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(application) as client:
        resp = client.get("/gateway/client-config", params={"client": "claude-code"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["auth_mode"] == "open"
        assert body["env"]["ANTHROPIC_AUTH_TOKEN"] == "unused"
        assert body["model_resolved"] is False
        assert any("No model is currently ready" in n for n in body["notes"])

        # A question that failed is not the answer "none".
        async def broken(*args, **kwargs):
            raise RuntimeError("no list")

        monkeypatch.setattr(Gateway, "list_models", broken)
        monkeypatch.setattr(Gateway, "endpoints", broken)
        body = client.get("/gateway/client-config",
                          params={"client": "claude-code"}).json()
        assert body["model_resolved"] is False
        assert any("could not find out which models are ready" in n
                   for n in body["notes"])
        assert not any("No model is currently ready" in n
                       for n in body["notes"])
        status = client.get("/subagents/swarm/status").json()
        assert status["gateway_load"] is None


# ==============================================================================
# 4. WS /local/terminal dual OpenAI + Anthropic env injection
# ==============================================================================


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
def test_local_terminal_injects_both_openai_and_anthropic_env(tmp_path):
    settings = dataclasses.replace(
        _fast(tmp_path), proxy_api_key="secret-proxy-key-never-in-banner"
    )
    application, _ = _app(settings, sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(application) as client:
        with local_terminal(client, "?model=Qwen/Qwen3-32B") as ws:
            ws.send_json({
                "type": "input",
                "data": (
                    "echo DUAL_${OPENAI_BASE_URL}_${ANTHROPIC_BASE_URL}_"
                    "${ANTHROPIC_MODEL}_${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC}\n"
                ),
            })
            deadline = time.monotonic() + 8.0
            seen = ""
            while time.monotonic() < deadline:
                seen += ws.receive_text()
                if "DUAL_http://127.0.0.1:" in seen and "_Qwen/Qwen3-32B_1" in seen:
                    break
            assert "DUAL_http://127.0.0.1:8000/v1_http://127.0.0.1:8000_Qwen/Qwen3-32B_1" in seen
            assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8000" in seen
            # Codex would ask OpenAI from here as well: the whole command.
            assert "codex asks OpenAI unless" in seen
            assert "codex -c model_provider=manifold -c" in seen
            # Secret credential lives in env only, NEVER printed in scrollback banner.
            assert "secret-proxy-key-never-in-banner" not in seen


# ==============================================================================
# 5. manifold-doctor Gateway, local runners, and Harness readiness check
# ==============================================================================


def test_doctor_reports_gateway_local_engines_and_harness(tmp_path, monkeypatch):
    monkeypatch.delenv("MANIFOLD_API_TOKEN", raising=False)
    home = tmp_path / "home"
    (home / ".claude.json").parent.mkdir(parents=True, exist_ok=True)
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"manifold": {}}}))

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "mock": True})
        if path == "/instances":
            return httpx.Response(200, json={
                "instances": [], "mock": True, "clouds_not_answering": [
                    {"provider": "gcp", "problem": "timed out", "on_record": []}]})
        if path == "/v1/models":
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": "Qwen/Qwen3-32B", "object": "model"}],
            })
        if path == "/local-runners":
            return httpx.Response(200, json={
                "engines": {
                    "mlx": {"available": True},
                    "llamacpp": {"available": True},
                    "ollama": {"available": False},
                },
                "runners": [{"id": "r1", "status": "running"}],
            })
        if path == "/harness/sessions":
            return httpx.Response(200, json={
                "sessions": [
                    {"id": "hs_1", "status": "completed"},
                    {"id": "hs_2", "status": "running"},
                ],
            })
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    lines, ok = doctor.diagnose(
        api_url="http://test",
        home=home,
        cwd=tmp_path,
        data_root=tmp_path,
        client=http,
    )
    report = "\n".join(lines)
    assert ok is True
    # "0 known" alone would read as "nothing runs" (Phase 255).
    assert "gcp did not say what is running there (timed out)" in report
    assert "gateway /v1 ready" in report
    assert "Qwen/Qwen3-32B" in report
    assert "local engines: mlx, llamacpp (1 managed runner(s) active)" in report
    assert "agent harness ready: 2 session(s) (1 active)" in report


# ==============================================================================
# 6. `manifold-agent` CLI end-to-end tests (one-shot, --resume, approvals,
#    Ctrl-C interrupt, /undo rollback, /teardown, --auto-gpu)
# ==============================================================================


def _make_cli(application, *, token: str = OWNER, inputs=None, json_mode: bool = False):
    buf: list[str] = []
    it = iter(inputs or [])

    def fake_input(prompt: str = "") -> str:
        buf.append(prompt)
        return next(it)

    transport = httpx.ASGITransport(app=application)
    http = httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )
    cli = agent_cli.AgentCLI(
        api_url="http://test",
        token=token,
        client=http,
        input_fn=fake_input,
        output_fn=buf.append,
        use_color=False,
        json_mode=json_mode,
        use_sse=False,
    )
    return cli, http, buf


def test_agent_cli_one_shot_json_and_resume(tmp_path, monkeypatch, capsys):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([
        Reply(content="One-shot answer: 42"),
        Reply(content="Resumed follow-up answer: 99"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def _run():
        # Run 1: one-shot headless with --json.
        cli1, http1, _ = _make_cli(application, json_mode=True)
        try:
            rc1 = await cli1.run_one_shot(
                "What is the answer?",
                model="scripted",
                no_workspace=True,
            )
        finally:
            await http1.aclose()
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out.strip())
        assert out1["status"] == "completed"
        assert out1["reply"] == "One-shot answer: 42"
        sid = out1["session_id"]

        # Run 2: --resume the exact same persisted session!
        cli2, http2, _ = _make_cli(application, json_mode=True)
        try:
            rc2 = await cli2.run_one_shot(
                "And now?",
                resume_id=sid,
            )
        finally:
            await http2.aclose()
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out.strip())
        assert out2["session_id"] == sid
        assert out2["reply"] == "Resumed follow-up answer: 99"

    with TestClient(application):
        asyncio.run(_run())


def test_agent_cli_inline_approval_view_and_approve(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"app.py": "x = 1\n"})
    # Mutating host shell command requires approval -> CLI prompts [a]/[d]/[v]!
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "touch approved_marker.txt"}, id="s1")]),
        Reply(content="shell command completed after inline approval"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def _run():
        # First 'v' (view full card JSON), then 'a' (approve).
        cli, http, buf = _make_cli(application, inputs=["v", "a"])
        try:
            await cli.open_or_resume_session(
                model="scripted",
                workspace_root=str(repo),
                initial_message="Create marker file",
            )
            view = await cli.follow_until_settled(interactive=True)
        finally:
            await http.aclose()
        assert view["status"] == "completed"
        assert (repo / "approved_marker.txt").is_file()
        rendered = "".join(buf)
        assert "Approval required" in rendered
        assert "approved (" in rendered
        assert "approved_marker.txt" in rendered

    with TestClient(application):
        asyncio.run(_run())


def test_agent_cli_headless_never_auto_approves_and_exits_2(tmp_path, monkeypatch, capsys):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"app.py": "x = 1\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "touch should_not_run.txt"}, id="s2")]),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def _run():
        cli, http, _ = _make_cli(application, json_mode=True)
        try:
            rc = await cli.run_one_shot(
                "Create file",
                model="scripted",
                workspace_root=str(repo),
            )
        finally:
            await http.aclose()
        assert rc == 2
        assert not (repo / "should_not_run.txt").exists()
        out = json.loads(capsys.readouterr().out.strip())
        assert out["status"] == "waiting_approval"

    with TestClient(application):
        asyncio.run(_run())


def test_agent_cli_ctrl_c_interrupts_gracefully(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([Reply(hang=True)])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def _run():
        cli, http, buf = _make_cli(application)
        calls = {"n": 0}

        async def raise_sigint(sid, *, interactive):
            calls["n"] += 1
            await asyncio.sleep(0.05)
            raise KeyboardInterrupt()

        cli._consume_poll_pass = raise_sigint
        try:
            await cli.open_or_resume_session(
                model="scripted",
                no_workspace=True,
                initial_message="Hang forever",
            )
            view = await cli.follow_until_settled(interactive=True)
        finally:
            await http.aclose()
        assert calls["n"] == 1
        assert "Interrupting session cleanly" in "".join(buf)
        assert view["status"] in ("paused", "running")  # interrupt requested cleanly

    with TestClient(application):
        asyncio.run(_run())


def test_agent_cli_slash_commands_undo_clients_and_guarded_teardown(tmp_path, monkeypatch):
    from asgi_lifespan import LifespanManager

    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"hello.txt": "original\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "hello.txt", "content": "modified\n"}, id="w1")]),
        Reply(content="wrote hello.txt"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)

    async def _run():
        async with LifespanManager(application):
            cli, http, buf = _make_cli(application, inputs=["a"])
            try:
                # Launch a clean mock GPU instance on the same event loop.
                launched = await cli._req("POST", "/instances", json_body={
                    "instance_type": "gpu_1x_a10",
                    "region": "us-east-1",
                    "filesystem": "manifold-data",
                })
                lid = launched["launch"]["id"]
                iid = None
                for _ in range(100):
                    lrow = await cli._req("GET", f"/launches/{lid}")
                    if lrow.get("status") == "active":
                        iid = lrow["lambda_instance_id"]
                        break
                    await asyncio.sleep(0.02)
                assert iid is not None

                await cli.open_or_resume_session(
                    model="scripted",
                    workspace_root=str(repo),
                    initial_message="Update hello.txt",
                )
                view = await cli.follow_until_settled(interactive=True)
                assert view["status"] == "completed"
                assert (repo / "hello.txt").read_text() == "modified\n"

                # /diff lists the auto checkpoint.
                assert await cli.handle_slash_command("/diff") == "continue"
                assert "Checkpoints (" in "".join(buf)

                # /undo rolls hello.txt back to "original\n"!
                assert await cli.handle_slash_command("/undo") == "continue"
                assert (repo / "hello.txt").read_text() == "original\n"

                # /clients claude-code prints copy-paste Claude Code command.
                buf.clear()
                assert await cli.handle_slash_command("/clients claude-code") == "continue"
                assert "ANTHROPIC_BASE_URL=" in "".join(buf)
                assert OWNER not in "".join(buf)

                # /gpu and /cost and /compact work cleanly.
                assert await cli.handle_slash_command("/gpu") == "continue"
                assert await cli.handle_slash_command("/cost") == "continue"
                assert await cli.handle_slash_command("/compact") == "continue"

                # /teardown issues rescue-first guarded DELETE (force=false)!
                buf.clear()
                assert await cli.handle_slash_command(f"/teardown {iid}") == "continue"
                assert "Guarded teardown requested" in "".join(buf)

                # /exit returns 'exit'.
                assert await cli.handle_slash_command("/exit") == "exit"
            finally:
                await http.aclose()

    asyncio.run(_run())


class _Breaks(httpx.AsyncByteStream):
    """A stream that ends as one does when the other program is gone."""

    async def __aiter__(self):
        yield b'id: 7\ndata: {"id": 7, "kind": "text_delta", "data": {"text": "Half"}}\n\n'
        raise httpx.ReadError("connection reset")


@pytest.mark.parametrize("comes_back", [True, False])
def test_agent_cli_outlives_a_broken_connection(monkeypatch, comes_back):
    """Phase 256: it ended with a traceback, and the session went on alone."""
    monkeypatch.setattr(agent_cli, "WAITS_AFTER_A_BREAK", (0, 0, 0))
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        asked.append(path)
        if path.endswith("/events"):
            if request.url.params["after"] == "0":
                return httpx.Response(200, stream=_Breaks())
            return httpx.Response(200, text='id: 9\ndata: {"id": 9, "kind": '
                                  '"session_status", "data": {"status": "completed"}}\n\n')
        gone = [p for p in asked if p == "/health"]
        if "/harness/sessions/hs_1/events" in asked and (len(gone) < 2 or not comes_back):
            raise httpx.ConnectError("nobody there")
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "mock": False})
        after_the_break = asked.count("/harness/sessions/hs_1/events") < 2
        return httpx.Response(200, json={
            "id": "hs_1", "status": "running" if after_the_break else "completed"})

    async def follow():
        out: list[str] = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                     base_url="http://test") as http:
            cli = agent_cli.AgentCLI(api_url="http://test", client=http,
                                     output_fn=out.append, use_color=False)
            cli.session_id = "hs_1"
            return await cli.follow_until_settled(interactive=False), "".join(out)

    if comes_back:
        view, text = asyncio.run(follow())
        assert view["status"] == "completed"
        assert "The connection to Manifold broke. Trying again." in text
        # Before anything else, whether it is Manifold that answers there.
        assert asked[1] == "/health"
    else:
        with pytest.raises(agent_cli.CliHttpError) as end:
            asyncio.run(follow())
        assert "--resume hs_1" in end.value.detail


def test_agent_cli_names_a_cloud_that_did_not_answer():
    """"none running" said nothing about the cloud that had not been read."""
    fleet = {"instances": [], "clouds_not_answering": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/instances":
            return httpx.Response(200, json=fleet)
        return httpx.Response(200, json={"runners": []})

    async def said(command: str) -> str:
        out: list[str] = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                     base_url="http://test") as http:
            cli = agent_cli.AgentCLI(api_url="http://test", client=http,
                                     output_fn=out.append, use_color=False)
            assert await cli.handle_slash_command(command) == "continue"
        return "".join(out)

    assert "none running" in asyncio.run(said("/gpu"))
    fleet["clouds_not_answering"] = [{
        "provider": "gcp", "problem": "Your Google login has expired",
        "last_answer_at": None, "on_record": [{"id": "box"}]}]
    for command in ("/gpu", "/teardown"):
        text = asyncio.run(said(command))
        assert "none running" not in text
        assert "gcp did not say what is running there" in text
        assert "Your Google login has expired" in text
        assert "1 launch(es) there may be running and billing" in text

    # Phase 262: nor about one that is off and still costs its disk.
    fleet.update(clouds_not_answering=[], turned_off=[{"id": "x", "name": "trainbox"}])
    assert "trainbox is turned off, not deleted" in asyncio.run(said("/gpu"))


def test_agent_cli_gives_a_new_session_mcp_servers(monkeypatch, capsys):
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "mock": True})
        sent.append(json.loads(request.content))
        return httpx.Response(422, json={"detail": "unknown MCP server 'gone'"})

    real = httpx.AsyncClient
    monkeypatch.setattr(agent_cli.httpx, "AsyncClient", lambda **kw: real(
        transport=httpx.MockTransport(handler), base_url="http://test"))
    start = ["--model", "m", "--no-workspace", "-p", "hello"]
    with pytest.raises(SystemExit) as end:
        agent_cli.main([*start, "--mcp", "docs", "--mcp", "gone"])
    assert end.value.code == 1 and "unknown MCP server 'gone'" in "".join(capsys.readouterr())
    with pytest.raises(SystemExit):
        agent_cli.main(start)
    assert [body.get("mcp_servers") for body in sent] == [["docs", "gone"], None]
    # One that exists keeps its tools, so this would do nothing.
    with pytest.raises(SystemExit) as end:
        agent_cli.main(["--resume", "hs_1", "--mcp", "docs"])
    assert end.value.code == 2 and "--mcp is for a new session" in capsys.readouterr().err
    assert len(sent) == 2


def test_agent_cli_auto_gpu_plan_confirm_and_deploy():
    """Verify --auto-gpu calls /models/plan, displays cost/VRAM, respects 'n'
    abort (zero deploys), and calls /models/deploy when confirmed with 'y'."""
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.url.path == "/models/plan":
            return httpx.Response(200, json={
                "verdict": "fits comfortably on 1x A100 80GB",
                "engine": "vllm",
                "deployable": True,
                "hourly_cost_usd": 1.29,
                "hardware": {
                    "source": "launch",
                    "provider": "lambda",
                    "instance_type": "gpu_1x_a100_sxm4",
                    "region": "us-east-1",
                },
                "memory": {"total_gb": 42.5, "available_gb": 80.0},
            })
        if request.url.path == "/models/deploy":
            return httpx.Response(202, json={
                "launch": {"id": "l-1"},
                "task": {"id": "t-1"},
            })
        if request.url.path == "/launches/l-1":
            return httpx.Response(200, json={"id": "l-1", "status": "active"})
        if request.url.path == "/tasks/t-1":
            return httpx.Response(200, json={"id": "t-1", "status": "running"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": "Qwen/Qwen3-32B", "object": "model"}],
            })
        return httpx.Response(404)

    async def _run():
        # 1) User says 'n' -> aborts cleanly, /models/deploy is NEVER called.
        http1 = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
        out1: list[str] = []
        cli1 = agent_cli.AgentCLI(
            api_url="http://test", client=http1, input_fn=lambda _: "n",
            output_fn=out1.append, use_color=False,
        )
        with pytest.raises(agent_cli.CliHttpError) as exc:
            await cli1.auto_gpu_deploy("Qwen/Qwen3-32B", poll_interval=0.01)
        assert "aborted" in exc.value.detail
        assert "$1.29/hr" in "".join(out1)
        assert not any(p == "/models/deploy" for _, p, _ in seen)
        await http1.aclose()

        # 2) User says 'y' -> calls /models/deploy with auto_launch=True and waits for ready!
        seen.clear()
        http2 = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
        out2: list[str] = []
        cli2 = agent_cli.AgentCLI(
            api_url="http://test", client=http2, input_fn=lambda _: "y",
            output_fn=out2.append, use_color=False,
        )
        res = await cli2.auto_gpu_deploy("Qwen/Qwen3-32B", poll_interval=0.01)
        assert res["launch"]["id"] == "l-1"
        deploy_calls = [b for _, p, b in seen if p == "/models/deploy"]
        assert len(deploy_calls) == 1
        assert deploy_calls[0]["auto_launch"] is True
        assert deploy_calls[0]["instance_type"] == "gpu_1x_a100_sxm4"
        await http2.aclose()

    asyncio.run(_run())
