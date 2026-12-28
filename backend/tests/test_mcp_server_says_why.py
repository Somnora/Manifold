"""An MCP server that does not start says why on its stderr, and Manifold passes
that on (Phase 360). With the real ones it was "Connection closed" for a missing
key, a wrong name and a folder that is not there."""

import json
import sys

import pytest

from app.harness import mcp_client as mc
from app.harness.runtime import _large_server

# What the real ones wrote (npm 11.6, uv 0.11, December 2026).
BRAVE = """npm warn deprecated @modelcontextprotocol/server-brave-search@0.6.2: Package no longer supported.
Error: BRAVE_API_KEY environment variable is required
"""
NPM = """npm error code E404
npm error 404 Not Found - GET https://registry.npmjs.org/server-nosuchthing - Not found
npm error 404
npm error 404  The requested resource 'server-nosuchthing@*' could not be found
npm error A complete log of this run can be found in: /home/.npm/_logs/debug-0.log
"""
NODE = """/srv/index.js:12
    throw new Error("a token is needed");
    ^

Error: a token is needed
    at Object.<anonymous> (/srv/index.js:12:11)
    at node:internal/main/run_main_module:36:49

Node.js v24.11.0
"""


def manager(entry: dict, **more) -> mc.McpClientManager:
    config = mc.load_mcp_config(json.dumps({"mcpServers": {"it": entry}}), environ={
        "A_KEY": "sk-very-secret-1234"})
    return mc.McpClientManager(lambda: config, **more)


async def why_not(entry: dict, **more) -> str:
    servers = manager(entry, **more)
    try:
        with pytest.raises(mc.McpServerUnavailable) as refused:
            await servers.listing("it")
        return refused.value.reason
    finally:
        await servers.close()


def program(text: str) -> dict:
    return {"command": sys.executable, "args": ["-c", text]}


@pytest.mark.parametrize("wrote, reason", [
    (BRAVE, "Error: BRAVE_API_KEY environment variable is required"),
    (NPM, "npm error 404 Not Found - GET https://registry.npmjs.org/server-nosuchthing - Not found "
          "npm error 404  The requested resource 'server-nosuchthing@*' could not be found"),
    (NODE, "/srv/index.js:12 Error: a token is needed"),
    ("\x1b[31mno such folder\x1b[0m", "no such folder")])
async def test_a_server_that_stops_is_quoted(wrote, reason, capsys):
    said = await why_not(program(f"import sys; sys.stderr.write({wrote!r}); sys.exit(1)"))
    assert said.endswith(f"Connection closed. It said: {reason}")
    assert wrote.strip() in capsys.readouterr().err         # and our log has all of it


async def test_a_server_that_says_nothing_is_not_made_to_say_something():
    assert (await why_not(program("raise SystemExit(1)"))).endswith("Connection closed")


async def test_a_key_that_it_prints_is_not_shown():
    entry = program("import os, sys; sys.exit('refused: ' + os.environ['KEY'])")
    said = await why_not({**entry, "env": {"KEY": "${A_KEY}"}})
    assert "It said: refused: [redacted]" in said and "very-secret" not in said


async def test_a_program_that_is_not_there(monkeypatch):
    monkeypatch.setattr(mc, "search_path", lambda path: "/nowhere")
    assert await why_not({"command": "nosuchprogram"}) == (
        "could not connect: there is no program 'nosuchprogram' on this computer")
    assert (await why_not({"command": "uvx", "args": ["mcp-server-git"]})).endswith(
        "no program 'uvx' on this computer; uv (https://docs.astral.sh/uv) brings it")


@pytest.mark.skipif(sys.platform == "win32", reason="a script as program")
async def test_a_first_start_that_takes_long_is_to_be_tried_again(tmp_path, monkeypatch):
    npx = tmp_path / "npx"
    npx.write_text("#!/bin/sh\nexec sleep 20\n")
    npx.chmod(0o755)
    monkeypatch.setattr(mc, "search_path", lambda path: f"{tmp_path}:{path}")
    said = await why_not({"command": "npx", "args": ["-y", "server"]}, connect_timeout=0.5)
    assert "did not finish connecting within 0.5 s; the first start downloads" in said


SERVER = """
import sys
sys.path[:0] = {path!r}
from mcp.server.fastmcp import FastMCP
server = FastMCP("it")
@server.tool()
def look(where: str) -> str:
    "{words}"
    return where
server.run()
"""


async def test_what_its_tools_cost_is_said():
    servers = manager(program(SERVER.format(path=[p for p in sys.path if p],
                                            words="word " * 700)))
    try:
        (before,) = (await servers.view())["servers"]
        assert before["tools_tokens"] is None               # not listed yet
        (after,) = (await servers.view(refresh=True))["servers"]
        assert 300 < after["tools_tokens"] < 2000
    finally:
        await servers.close()


def test_a_full_window_names_the_server_that_fills_it():
    def tool(name: str, size: int) -> dict:
        return {"type": "function", "function": {
            "name": name, "description": "x" * size, "parameters": {}}}

    session = {"tool_mode": "native", "tools_json": json.dumps(
        [tool("read_file", 9000), tool("mcp__notion__a", 30_000), tool("mcp__notion__b", 30_000),
         tool("mcp__time__now", 100)])}
    said = _large_server(session, 32_768)
    assert "the tools of the MCP server notion. A new session without it" in said
    assert _large_server(session, 1_000_000) == ""
    assert _large_server({"tool_mode": "native", "tools_json": "[]"}, 8000) == ""
