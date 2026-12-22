"""Phase 119 review round 16: the MCP fixer's findings.

conf0      An HTTP MCP server that restarted, or let the session expire,
           answers every request on the old session with HTTP 404. The SDK
           turns that into a locally made error (code 32600, "Session
           terminated"). The round-15 ping took it as "the server answered",
           so the view said connected:true forever, the old listing was
           trusted, every call failed and nothing reconnected.
contested0 An HTTP server that answers the ping with an HTTP error status
           (400, 500): the SDK raises inside its transport's task group, so
           the ping tore down the whole connection and cut every call
           running on it.
dupe       A server's own JSON-RPC error answer with code -32000 (the first
           code of the server-error range) was taken as the SDK's "connection
           closed" report (same code), so a plain view closed a working
           connection and cut its calls. Same class on the call path: a
           -32000 answer to one call stopped the connection and cut the
           other calls running on it.

The rule this file pins: a connection has ENDED only when the transport
says so (a write that cannot be sent) or the HTTP transport's own
session-ended signal arrives. Any other answer, an HTTP error status or a
JSON-RPC error included, means the server answered, and a ping never tears
a connection down. No answer in time, or an answer that cannot be told
from a closed connection (-32000), is "cannot tell" (connected null), and
the connection is kept.

The HTTP servers are in-process httpx.MockTransport handlers speaking
streamable HTTP to the real SDK client, through the production
default_connector. No network, no subprocess.
"""

from __future__ import annotations

import asyncio
import functools
import json

import anyio
import httpx
import pytest
from mcp import types
from mcp.shared.exceptions import McpError

from app.harness.mcp_client import (
    McpClientManager,
    _ping_request_id,
    default_connector,
    load_mcp_config,
)
from tests.test_harness_mcp_client import make_fake_server, make_manager, other_tasks

URL = "https://mcp.example.invalid/mcp"


@pytest.fixture(autouse=True)
def _no_proxy_env(monkeypatch):
    # httpx would route a request through a proxy named in the environment;
    # these tests must never leave the process.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)


class HttpServer:
    """A streamable-HTTP MCP server inside an httpx.MockTransport.

    - `restart()`: the server forgets every session, as after a redeploy or
      an idle timeout; requests on an old session get HTTP 404.
    - `forget_always`: every request after initialize gets 404.
    - `forget_calls`: every tools/call gets 404 (the session is never found
      for it, even on a new connection).
    - `ping_status`: answer ping with this HTTP status (and no body).
    - `ping_error`: answer ping with this JSON-RPC error code.
    - `ping_delay`: answer ping after this many seconds.
    - `ping_raises`: the ping's HTTP request fails at the network level.
    - tools/call "slow" sleeps `slow_seconds`; "fail32000" gets a JSON-RPC
      error -32000; anything else answers "ran <name>". `ran` lists the
      calls the server actually executed."""

    def __init__(self) -> None:
        self.gen = 1
        self.sid: str | None = None
        self.posts: list[str] = []
        self.ran: list[str] = []
        self.forget_always = False
        self.forget_calls = False
        self.ping_status: int | None = None
        self.ping_error: int | None = None
        self.ping_delay = 0.0
        self.ping_raises = False
        self.slow_seconds = 0.6
        self.call_status: int | None = None

    def restart(self) -> None:
        self.gen += 1
        self.sid = None

    def connector(self):
        return functools.partial(default_connector, http_transport=httpx.MockTransport(self.handle))

    def initializes(self) -> int:
        return self.posts.count("initialize")

    @staticmethod
    def _answer(body: dict, result: dict | None = None, error: dict | None = None) -> httpx.Response:
        payload = {"jsonrpc": "2.0", "id": body["id"]}
        payload.update({"error": error} if error is not None else {"result": result})
        return httpx.Response(200, headers={"content-type": "application/json"}, json=payload)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(405)          # no standalone SSE stream
        if request.method == "DELETE":
            return httpx.Response(200)
        body = json.loads(request.content)
        method = body.get("method")
        self.posts.append(method)
        if method == "initialize":
            self.sid = f"S{self.gen}-{self.initializes()}"
            response = self._answer(body, {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}}, "serverInfo": {"name": "web", "version": "1"}})
            response.headers["mcp-session-id"] = self.sid
            return response
        if (self.forget_always or request.headers.get("mcp-session-id") != self.sid
                or (self.forget_calls and method == "tools/call")):
            return httpx.Response(404)          # this server does not know the session
        if "id" not in body:
            return httpx.Response(202)          # a notification
        if method == "ping":
            if self.ping_raises:
                raise httpx.ConnectError("the ping could not reach the server", request=request)
            if self.ping_delay:
                await anyio.sleep(self.ping_delay)
            if self.ping_status is not None:
                return httpx.Response(self.ping_status)
            if self.ping_error is not None:
                return self._answer(body, error={"code": self.ping_error, "message": "Server error: busy"})
            return self._answer(body, {})
        if method == "tools/list":
            return self._answer(body, {"tools": [
                {"name": "echo", "inputSchema": {"type": "object"}},
                {"name": "slow", "inputSchema": {"type": "object"}},
                {"name": "fail32000", "inputSchema": {"type": "object"}},
                {"name": f"tool_gen{self.gen}", "inputSchema": {"type": "object"}},
            ]})
        if method == "tools/call":
            if self.call_status is not None:
                return httpx.Response(self.call_status)
            name = body["params"]["name"]
            if name == "fail32000":
                return self._answer(body, error={"code": -32000, "message": "Server error: upstream down"})
            if name == "slow":
                await anyio.sleep(self.slow_seconds)
            self.ran.append(name)
            return self._answer(body, {"content": [{"type": "text", "text": f"ran {name}"}]})
        return self._answer(body, error={"code": -32601, "message": "no such method"})


def http_manager(server: HttpServer, **kwargs) -> McpClientManager:
    text = json.dumps({"mcpServers": {"web": {"url": URL}}})
    return McpClientManager(lambda: load_mcp_config(text, {}), connector=server.connector(), **kwargs)


def entry_of(view: dict) -> dict:
    return view["servers"][0]


def tool_names(entry: dict) -> list[str]:
    return sorted(tool["name"] for tool in entry["tools"] or [])


# =============================================================================
# conf0: the HTTP transport's session-ended signal ends the connection
# =============================================================================


async def test_conf0_an_http_session_the_server_forgot_is_not_reported_connected():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.restart()
        entry = entry_of(await manager.view())
        # Before the fix: connected True with the forgotten session's tools.
        assert entry["connected"] is False, entry
        assert entry["tools"] is None and entry["connect_error"], entry
        assert server.initializes() == 1          # a view without refresh starts nothing
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_refresh_reconnects_an_http_session_the_server_forgot():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.restart()
        entry = entry_of(await manager.view(refresh=True))
        # Before the fix: no second initialize, and generation 1's tools.
        assert server.initializes() == 2
        assert entry["connected"] is True and "tool_gen2" in tool_names(entry), entry
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_the_listing_is_read_again_after_the_server_forgot_the_session():
    server = HttpServer()
    manager = http_manager(server)
    try:
        assert "tool_gen1" in (await manager.listing("web")).listed_names
        server.restart()
        listing = await manager.listing("web")
        assert "tool_gen2" in listing.listed_names and "tool_gen1" not in listing.listed_names
        assert server.initializes() == 2
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_a_call_on_a_forgotten_session_reconnects_and_is_sent_once_more():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.restart()
        result = await manager.call("web", "echo", {})
        # Before the fix: "rejected the call to echo: Session terminated (code 32600)".
        assert (result.ok, result.text) == (True, "ran echo"), result.text
        assert server.ran == ["echo"]             # executed exactly once
        assert server.posts.count("tools/call") == 2 and server.initializes() == 2
        # The new connection is used from now on.
        assert (await manager.call("web", "echo", {})).ok
        assert server.initializes() == 2
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_a_retry_that_is_also_refused_says_the_tool_did_not_run():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.forget_calls = True
        result = await manager.call("web", "echo", {})
        assert (result.ok, result.error_kind) == (False, "not_connected"), result.text
        assert "HTTP 404" in result.text and "did not run" in result.text, result.text
        # One reconnect, one re-send, then it stops; the server ran nothing.
        assert server.posts.count("tools/call") == 2 and server.initializes() == 2
        assert server.ran == []
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_a_lazy_first_connect_whose_call_is_refused_is_not_retried():
    """The call's one connection attempt was the lazy first connect, so a
    404 on its send is reported, not reconnected again (same budget as a
    request that never left)."""
    server = HttpServer()
    original = server.handle

    async def forget_after_listing(request):
        response = await original(request)
        if request.method == "POST" and json.loads(request.content).get("method") == "tools/list":
            server.forget_always = True
        return response

    server.handle = forget_after_listing
    manager = http_manager(server)
    try:
        result = await manager.call("web", "echo", {})
        assert (result.ok, result.error_kind) == (False, "not_connected"), result.text
        assert server.posts.count("tools/call") == 1 and server.initializes() == 1
        assert server.ran == []
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_session_terminated_from_a_stdio_server_is_an_answer():
    """Only the HTTP transport makes the session-ended signal. A stdio
    server that answers a ping with the same code and message answered."""

    def factory():
        srv = make_fake_server()

        async def ping(_req):
            raise McpError(types.ErrorData(code=32600, message="Session terminated"))

        srv._mcp_server.request_handlers[types.PingRequest] = ping
        return srv

    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": factory})
    try:
        await manager.listing("fake")
        entry = entry_of(await manager.view())
        assert entry["connected"] is True, entry
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()
    assert other_tasks() == []


# =============================================================================
# contested0: an HTTP error status answering the ping is an answer
# =============================================================================


# 502/503/504 are a gateway saying it could not reach the server: no answer
# (review round 19, tests/test_harness_r19_mcp.py).
@pytest.mark.parametrize("status", [400, 500])
async def test_contested0_an_http_error_answer_to_the_ping_is_an_answer_and_cuts_nothing(status):
    server = HttpServer()
    server.ping_status = status
    manager = http_manager(server)
    try:
        await manager.listing("web")
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.15)
        entry = entry_of(await manager.view())
        # Before the fix: connected False (HTTPStatusError) and the running
        # call came back connection_lost.
        assert entry["connected"] is True and entry["connect_error"] is None, entry
        listing = await manager.listing("web")                  # what a session create does
        assert "slow" in listing.listed_names
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_a_ping_that_cannot_reach_the_server_is_unknown_and_cuts_nothing():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.ping_raises = True
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.15)
        entry = entry_of(await manager.view())
        assert entry["connected"] is None and entry["connect_error"] is None, entry
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_a_slow_http_ping_is_unknown_and_cuts_nothing():
    server = HttpServer()
    manager = http_manager(server, ping_timeout=0.2)
    try:
        await manager.listing("web")
        server.ping_delay = 0.5
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.05)
        entry = entry_of(await manager.view())
        assert entry["connected"] is None and entry["tools"], entry
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        await asyncio.sleep(0.5)                 # the late answer arrives and is dropped
        server.ping_delay = 0.0
        assert entry_of(await manager.view())["connected"] is True
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_an_ordinary_ping_and_call_are_unchanged():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        entry = entry_of(await manager.view())
        assert entry["connected"] is True and "echo" in tool_names(entry)
        assert (await manager.call("web", "echo", {})).text == "ran echo"
        assert server.posts.count("ping") == 1 and server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


# =============================================================================
# dupe: a server's own -32000 answer is not "the connection closed"
# =============================================================================


async def test_dupe_an_http_servers_own_minus_32000_ping_answer_keeps_the_connection():
    server = HttpServer()
    server.ping_error = -32000
    manager = http_manager(server)
    try:
        await manager.listing("web")
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.15)
        entry = entry_of(await manager.view())
        # -32000 is also the SDK's own "connection closed" code, so which
        # one it was cannot be told: null, and the connection is kept.
        assert entry["connected"] is None and entry["tools"], entry
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        await manager.listing("web")
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_dupe_an_in_memory_servers_own_minus_32000_ping_answer_keeps_the_connection():
    """The finder's probe (probes/r16-mcp/ping_32000.py) as a test."""

    def factory():
        srv = make_fake_server()

        async def ping(_req):
            raise McpError(types.ErrorData(code=-32000, message="Server error: upstream busy"))

        srv._mcp_server.request_handlers[types.PingRequest] = ping
        return srv

    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": factory})
    try:
        await manager.listing("fake")
        running = asyncio.create_task(manager.call("fake", "slow", {"seconds": 0.6}))
        await asyncio.sleep(0.15)
        entry = entry_of(await manager.view())
        # Before the fix: connected False, "the connection to it had ended",
        # and the running call came back connection_lost.
        assert entry["connected"] is None and entry["connect_error"] is None, entry
        result = await running
        assert (result.ok, result.text) == (True, "late"), result.text
        await manager.listing("fake")
        await manager.listing("fake")
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_dupe_a_minus_32000_answer_to_one_call_does_not_cut_the_others():
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.15)
        result = await manager.call("web", "fail32000", {})
        # The outcome stays "unknown" (it cannot be told from the SDK's
        # own "connection closed"), but the connection is not stopped.
        assert (result.ok, result.error_kind) == (False, "connection_lost"), result.text
        assert "whether the tool ran is unknown" in result.text
        assert "upstream down" in result.text and "-32000" in result.text
        other = await running
        # Before the fix: the connection was stopped, so this came back
        # connection_lost too.
        assert (other.ok, other.text) == (True, "ran slow"), other.text
        assert server.initializes() == 1
    finally:
        await manager.close()
    assert other_tasks() == []


# =============================================================================
# same class: the connection closed on our side while the ping waited
# =============================================================================


async def test_a_connection_that_closed_during_the_ping_is_ended_whatever_the_ping_got():
    """The owner task ended while the ping waited (its transport failed).
    Whatever the ping itself returned, the connection is gone: the listing
    is read again on a new connection, never handed back from the old one."""
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        await manager.listing("fake")
        conn = manager._conns["fake"]

        async def ping_while_the_transport_fails():
            connectors.drop("fake")
            await asyncio.wait({conn.task})
            return types.EmptyResult()        # as if it had been answered

        conn.session.send_ping = ping_while_the_transport_fails
        listing = await manager.listing("fake")
        assert listing.listed_names
        assert connectors.opens["fake"] == 2
        assert manager._conns["fake"] is not conn and manager._conns["fake"].alive
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_contested0_an_http_error_answer_to_a_tool_call_is_not_turned_into_a_refusal():
    """Only pings are rewritten. An error status answering a tools/call may
    come after the tool ran, so it stays "whether the tool ran is unknown"
    (the SDK's own handling, unchanged), never "the server rejected it"."""
    server = HttpServer()
    manager = http_manager(server)
    try:
        await manager.listing("web")
        server.call_status = 500
        result = await manager.call("web", "echo", {})
        assert (result.ok, result.error_kind) == (False, "connection_lost"), result.text
        assert "whether the tool ran is unknown" in result.text
    finally:
        await manager.close()
    assert other_tasks() == []


def test_only_a_small_posted_ping_is_recognised():
    def post(body) -> httpx.Request:
        return httpx.Request("POST", URL, json=body)

    assert _ping_request_id(post({"jsonrpc": "2.0", "id": 7, "method": "ping"})) == 7
    assert _ping_request_id(post({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                                  "params": {"name": "ping"}})) is None
    assert _ping_request_id(post({"jsonrpc": "2.0", "id": 7, "result": {}})) is None   # an answer
    assert _ping_request_id(post({"jsonrpc": "2.0", "method": "ping"})) is None         # no id
    assert _ping_request_id(post({"jsonrpc": "2.0", "id": 7, "method": "ping",
                                  "params": {"pad": "x" * 300}})) is None              # too long
    assert _ping_request_id(httpx.Request("POST", URL, content=b"[" * 200)) is None
    assert _ping_request_id(httpx.Request("GET", URL)) is None


# =============================================================================
# mcp 1.30: the SDK follows redirects itself, within one server only
# =============================================================================


@pytest.mark.parametrize("location, followed", [
    ("/mcp/", True),                                 # the same server, another path
    ("https://docs.example.com/mcp/", True),
    ("https://elsewhere.example.net/mcp/", False),
    ("https://docs.example.com:8443/mcp/", False),   # another port is another server
    ("http://docs.example.com/mcp/", False),         # the token would travel unencrypted
])
async def test_a_redirect_never_takes_the_token_to_another_server(location, followed):
    """The SDK does not read the client's follow_redirects any more, so this
    checks where the requests, and the token on them, really went."""
    server, tokens = HttpServer(), {}

    async def handle(request: httpx.Request) -> httpx.Response:
        tokens[str(request.url)] = request.headers.get("authorization")
        if str(request.url) == "https://docs.example.com/mcp":
            return httpx.Response(307, headers={"location": location})
        return await server.handle(request)

    text = json.dumps({"mcpServers": {"docs": {"url": "https://docs.example.com/mcp",
                                               "headers": {"Authorization": "Bearer ${DOCS}"}}}})
    manager = McpClientManager(
        lambda: load_mcp_config(text, {"DOCS": "docs-value-123"}),
        connector=functools.partial(default_connector, http_transport=httpx.MockTransport(handle)))
    try:
        result = await manager.call("docs", "echo", {})
    finally:
        await manager.close()

    asked = {"https://docs.example.com/mcp": "Bearer docs-value-123"}
    if followed:
        asked["https://docs.example.com/mcp/"] = "Bearer docs-value-123"
        assert result.ok and server.ran == ["echo"]
    else:
        assert not result.ok and result.error_kind == "not_connected"
        assert f"Redirect to {location} not followed" in result.text
    assert tokens == asked
