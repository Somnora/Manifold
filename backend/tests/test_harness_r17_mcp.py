"""Phase 119 review round 17: the MCP fixer's finding.

contested0 The SDK (mcp 1.28, streamable_http.py _handle_post_request)
           turns EVERY HTTP 404 answering a request into its locally made
           "Session terminated" error (code 32600), whether or not the
           connection holds a session id. Round 16 read that error as "the
           server no longer has this connection's session, so it did not
           process the request" for every HTTP server. That reading rests on
           the MCP spec's rule for a request CARRYING a session id. A
           stateless server never gives one, so there a 404 is just the
           server's answer and says nothing about whether a tool ran. Round
           16 therefore re-sent a call that had run (and then said it "did
           not run"), and a ping answered 404 closed the connection and cut
           the calls running on it.

The rule this file pins: the 404 signal means "session ended" only when the
connection holds a session id. On a connection without one, a ping answered
404 was answered (the connection is kept), and a call answered 404 is sent
once and reported as outcome unknown.

The servers are in-process httpx.MockTransport handlers speaking streamable
HTTP to the real SDK client, through the production default_connector. No
network, no subprocess.
"""

from __future__ import annotations

import asyncio
import json

import anyio
import httpx

from app.harness.tools.mcp_tools import OUTCOME_UNKNOWN_KINDS
from tests.test_harness_mcp_client import other_tasks
from tests.test_harness_r16_mcp import HttpServer, _no_proxy_env, entry_of, http_manager  # noqa: F401


class StatelessServer(HttpServer):
    """A streamable-HTTP server that gives no Mcp-Session-Id (stateless),
    as FastMCP with stateless_http=True and many gateways do.

    - `run_then_404`: tools/call names that RUN, then are answered HTTP 404
      (for example a handler or proxy that maps a not-found result to 404).
    - `ping_404`: ping is answered HTTP 404.
    - tools/call "slow" sleeps `slow_seconds`; anything else answers
      "ran <name>". `ran` lists the calls the server actually executed."""

    def __init__(self) -> None:
        super().__init__()
        self.run_then_404: set[str] = set()
        self.ping_404 = False
        self.session_ids_sent: set[str | None] = set()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method in ("GET", "DELETE"):
            return httpx.Response(405)
        body = json.loads(request.content)
        method = body.get("method")
        self.posts.append(method)
        self.session_ids_sent.add(request.headers.get("mcp-session-id"))
        if method == "initialize":
            return self._answer(body, {      # no mcp-session-id header
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}}, "serverInfo": {"name": "web", "version": "1"}})
        if "id" not in body:
            return httpx.Response(202)
        if method == "ping":
            return httpx.Response(404) if self.ping_404 else self._answer(body, {})
        if method == "tools/list":
            return self._answer(body, {"tools": [
                {"name": "charge_card", "inputSchema": {"type": "object"}},
                {"name": "slow", "inputSchema": {"type": "object"}},
                {"name": "echo", "inputSchema": {"type": "object"}}]})
        if method == "tools/call":
            name = body["params"]["name"]
            if name == "slow":
                await anyio.sleep(self.slow_seconds)
            self.ran.append(name)
            if name in self.run_then_404:
                return httpx.Response(404)
            return self._answer(body, {"content": [{"type": "text", "text": f"ran {name}"}]})
        return self._answer(body, error={"code": -32601, "message": "no such method"})


async def test_contested0_a_stateless_call_answered_404_is_sent_once_and_reported_unknown():
    server = StatelessServer()
    server.run_then_404 = {"charge_card"}
    manager = http_manager(server)
    try:
        await manager.listing("web")
        result = await manager.call("web", "charge_card", {})
        # Before the fix: a reconnect and a second send, so the server ran
        # it twice, then "not_connected ... so charge_card did not run".
        assert server.ran == ["charge_card"], server.ran
        assert server.posts.count("tools/call") == 1 and server.initializes() == 1
        assert server.session_ids_sent == {None}
        assert result.ok is False
        assert result.error_kind in OUTCOME_UNKNOWN_KINDS, (result.error_kind, result.text)
        assert "did not run" not in result.text and "unknown" in result.text, result.text
        assert "404" in result.text, result.text
        # The connection is kept: the server answered.
        assert (await manager.call("web", "echo", {})).text == "ran echo"
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_a_stateless_lazy_first_call_answered_404_is_not_resent():
    server = StatelessServer()
    server.run_then_404 = {"charge_card"}
    manager = http_manager(server)
    try:
        result = await manager.call("web", "charge_card", {})
        assert server.ran == ["charge_card"] and server.initializes() == 1
        assert result.error_kind in OUTCOME_UNKNOWN_KINDS, (result.error_kind, result.text)
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_a_stateless_ping_answered_404_keeps_the_connection_and_its_calls():
    server = StatelessServer()
    server.ping_404 = True
    manager = http_manager(server)
    try:
        await manager.listing("web")
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.2)
        entry = entry_of(await manager.view())
        # Before the fix: connected False, "the connection to it had ended",
        # and the running call came back connection_lost.
        assert entry["connected"] is True and entry["connect_error"] is None, entry
        # What a session create and a run start do: no reconnect either.
        assert "slow" in (await manager.listing("web")).listed_names
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_the_connection_knows_whether_the_server_gave_it_a_session_id():
    """The rule rests on this: a stateful server's connection holds the id
    it gave on initialize, a stateless server's holds none."""
    stateful, stateless = HttpServer(), StatelessServer()
    managers = [http_manager(stateful), http_manager(stateless)]
    try:
        for manager in managers:
            await manager.listing("web")
        assert managers[0]._conns["web"].session.has_session_id() is True
        assert managers[1]._conns["web"].session.has_session_id() is False
    finally:
        for manager in managers:
            await manager.close()
    assert other_tasks() == []
