"""Phase 119 review round 19: the MCP fixer's findings.

conf0  The HTTP client under the streamable HTTP transport had a fixed read
       timeout (HTTP_TIMEOUT, read=300 s), while a server's
       call_timeout_seconds may be up to 3600 s. The read timeout then ended
       a call before the call's own deadline:
       - a server answering with plain JSON: the ReadTimeout escaped into the
         SDK's transport task group, which ended the whole connection and
         cut every call running on it ("connection_lost");
       - a server answering with an SSE stream that stays silent while the
         tool runs: the SDK stopped reading at the read timeout, so the
         answer that came later was dropped and the call reported "did not
         answer within N s" although the server had answered.
       With the default settings (60 s call, 300 s read) a call that had
       already timed out still ended the connection later, when its POST
       reached the read timeout.
conf1  A ping answered 502, 503 or 504 was read as "the server answered"
       (connected: true). Those statuses come from a gateway or proxy saying
       the MCP server behind it could not be reached, so the truth is
       "cannot tell" (connected: null).

The rule this file pins: a call's own deadline always expires first (the
read timeout is sized from the server's call timeout), a read timeout never
ends the connection, and a gateway status answering a ping is no answer.

Timeouts need a real httpx transport (httpx.MockTransport has none), so the
conf0 server is a tiny HTTP/1.1 server on a Unix socket in a temp directory:
no network. HTTP_TIMEOUT and the margin are scaled down (1 s stands in for
300 s). conf1 uses the round-16 MockTransport server.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import tempfile
import time

import httpx
import pytest

from app.harness import mcp_client as mc
from tests.test_harness_mcp_client import other_tasks
from tests.test_harness_r16_mcp import HttpServer, _no_proxy_env, entry_of, http_manager  # noqa: F401


class UdsServer:
    """A minimal streamable-HTTP MCP server on a Unix socket, one request per
    HTTP connection. tools/call "slow" answers after `slow_seconds`; "echo"
    answers at once. With `sse`, a tools/call is answered by an SSE stream
    whose headers go out at once and which stays silent until the answer."""

    def __init__(self, *, sse: bool = False, slow_seconds: float = 2.0) -> None:
        self.sse = sse
        self.slow_seconds = slow_seconds
        self.posts: list[str] = []
        self.ran: list[str] = []
        self._dir = tempfile.mkdtemp(prefix="mcp19")
        self.path = os.path.join(self._dir, "s")
        self._server: asyncio.AbstractServer | None = None
        self._handlers: set[asyncio.Task] = set()

    async def __aenter__(self) -> "UdsServer":
        self._server = await asyncio.start_unix_server(self._handle, path=self.path)
        return self

    async def __aexit__(self, *exc) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()
        # A request the client gave up on may still be "running" here (the
        # slow tool sleeps on): stop it, so no task outlives the test.
        for task in list(self._handlers):
            task.cancel()
        await asyncio.gather(*self._handlers, return_exceptions=True)
        # Let asyncio finalize the client's closed stream generators.
        await asyncio.sleep(0.05)
        # Python 3.14+ unlinks the Unix socket automatically on Server.close().
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        os.rmdir(self._dir)

    def transport(self) -> httpx.AsyncHTTPTransport:
        return httpx.AsyncHTTPTransport(uds=self.path)

    def initializes(self) -> int:
        return self.posts.count("initialize")

    @staticmethod
    async def _reply(writer, status: str, body: bytes = b"", content_type: str = "application/json") -> None:
        writer.write(f"HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\n"
                     f"content-length: {len(body)}\r\nconnection: close\r\n\r\n".encode() + body)
        await writer.drain()

    async def _handle(self, reader, writer) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._handlers.add(task)
        try:
            request_line = (await reader.readline()).decode().split()
            headers = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b""):
                    break
                name, value = line.decode().split(":", 1)
                headers[name.strip().lower()] = value.strip()
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            if not request_line or request_line[0] != "POST":
                await self._reply(writer, "405 Method Not Allowed")
                return
            message = json.loads(body)
            method = message.get("method")
            self.posts.append(method)
            if "id" not in message:
                await self._reply(writer, "202 Accepted")
                return
            if method == "initialize":
                result = {"protocolVersion": message["params"]["protocolVersion"],
                          "capabilities": {"tools": {}}, "serverInfo": {"name": "u", "version": "1"}}
            elif method == "tools/list":
                result = {"tools": [{"name": "slow", "inputSchema": {"type": "object"}},
                                    {"name": "echo", "inputSchema": {"type": "object"}}]}
            elif method == "tools/call":
                name = message["params"]["name"]
                answer = {"content": [{"type": "text", "text": f"ran {name}"}]}
                if self.sse:
                    writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                                 b"connection: close\r\n\r\n")
                    await writer.drain()
                if name == "slow":
                    await asyncio.sleep(self.slow_seconds)
                self.ran.append(name)
                payload = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer})
                if self.sse:
                    writer.write(f"event: message\ndata: {payload}\n\n".encode())
                    await writer.drain()
                    return
                await self._reply(writer, "200 OK", payload.encode())
                return
            else:
                result = {}
            await self._reply(writer, "200 OK",
                              json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode())
        except (ConnectionError, asyncio.IncompleteReadError):
            pass                                  # the client gave up on this request
        finally:
            writer.close()
            self._handlers.discard(task)


def uds_manager(server: UdsServer, entry: dict, **kwargs) -> mc.McpClientManager:
    text = json.dumps({"mcpServers": {"u": {"url": "http://localhost/mcp", **entry}}})
    return mc.McpClientManager(
        lambda: mc.load_mcp_config(text, {}),
        connector=functools.partial(mc.default_connector, http_transport=server.transport()),
        **kwargs)


@pytest.fixture
def scaled_read_timeout(monkeypatch):
    """HTTP_TIMEOUT read=1 s stands in for the real 300 s; margin 0.5 s."""
    monkeypatch.setattr(mc, "HTTP_TIMEOUT", httpx.Timeout(30, read=1.0))
    monkeypatch.setattr(mc, "HTTP_READ_MARGIN_SECONDS", 0.5)


# =============================================================================
# conf0: the call's own deadline expires first; a read timeout ends nothing
# =============================================================================


async def test_conf0_a_json_answer_later_than_the_read_timeout_arrives_within_the_call_timeout(
        scaled_read_timeout):
    async with UdsServer() as server:
        manager = uds_manager(server, {"call_timeout_seconds": 4})
        try:
            await manager.listing("u")
            first, second = await asyncio.gather(
                manager.call("u", "slow", {}), manager.call("u", "slow", {}))
            # Before the fix: both "connection_lost ... (ReadTimeout)" at 1 s.
            assert (first.ok, first.text) == (True, "ran slow"), first.text
            assert (second.ok, second.text) == (True, "ran slow"), second.text
            assert server.initializes() == 1
        finally:
            await manager.close()
    assert other_tasks() == []


async def test_conf0_a_silent_sse_answer_later_than_the_read_timeout_is_not_dropped(scaled_read_timeout):
    async with UdsServer(sse=True) as server:
        manager = uds_manager(server, {"call_timeout_seconds": 4})
        try:
            await manager.listing("u")
            started = time.monotonic()
            result = await manager.call("u", "slow", {})
            # Before the fix: "u did not answer slow within 4 s" after 4 s,
            # although the server answered at 2 s.
            assert (result.ok, result.text) == (True, "ran slow"), result.text
            assert time.monotonic() - started < 3.5
        finally:
            await manager.close()
    assert other_tasks() == []


async def test_conf0_a_timed_out_calls_post_reaching_the_read_timeout_does_not_end_the_connection(
        monkeypatch):
    # The default-settings case, scaled: the call's deadline (0.3 s) is far
    # below the read timeout (1 s), so the call times out first, but its
    # POST stays open until the read timeout.
    monkeypatch.setattr(mc, "HTTP_TIMEOUT", httpx.Timeout(30, read=1.0))
    monkeypatch.setattr(mc, "HTTP_READ_MARGIN_SECONDS", 0.1)
    async with UdsServer(slow_seconds=2.0) as server:
        manager = uds_manager(server, {"call_timeout_seconds": 0.3})
        try:
            await manager.listing("u")
            result = await manager.call("u", "slow", {})
            assert result.error_kind == "timeout", result.text
            assert "within 0.3 s" in result.text and "may still complete" in result.text
            await asyncio.sleep(1.0)              # the slow POST reaches the read timeout
            # Before the fix: connected False, connect_error "ReadTimeout":
            # the timed-out call's POST had ended the connection.
            entry = entry_of(await manager.view())
            assert entry["connected"] is True and entry["connect_error"] is None, entry
            later = await manager.call("u", "echo", {})
            assert (later.ok, later.text) == (True, "ran echo"), later.text
            assert server.initializes() == 1
        finally:
            await manager.close()
    assert other_tasks() == []


async def test_conf0_the_managers_default_call_timeout_sizes_the_read_timeout(
        scaled_read_timeout, monkeypatch):
    # No call_timeout_seconds in the entry: the manager's default applies,
    # and the production connector (no connector passed) must know it.
    async with UdsServer() as server:
        real = mc.default_connector
        monkeypatch.setattr(mc, "default_connector",
                            functools.partial(real, http_transport=server.transport()))
        text = json.dumps({"mcpServers": {"u": {"url": "http://localhost/mcp"}}})
        manager = mc.McpClientManager(lambda: mc.load_mcp_config(text, {}), call_timeout=4)
        try:
            result = await manager.call("u", "slow", {})
            assert (result.ok, result.text) == (True, "ran slow"), result.text
        finally:
            await manager.close()
    assert other_tasks() == []


async def test_conf0_a_timeout_argument_never_lengthens_the_servers_call_timeout():
    # The read timeout is sized from the server's call timeout, so a longer
    # per-call timeout could not be honoured over HTTP: it is capped.
    server = HttpServer()
    server.slow_seconds = 0.6
    text = json.dumps({"mcpServers": {"web": {"url": "https://mcp.example.invalid/mcp",
                                              "call_timeout_seconds": 0.2}}})
    manager = mc.McpClientManager(lambda: mc.load_mcp_config(text, {}), connector=server.connector())
    try:
        await manager.listing("web")
        result = await manager.call("web", "slow", {}, timeout=30)
        assert result.error_kind == "timeout" and "within 0.2 s" in result.text, result.text
        shorter = await manager.call("web", "slow", {}, timeout=0.1)
        assert shorter.error_kind == "timeout" and "within 0.1 s" in shorter.text, shorter.text
    finally:
        await manager.close()
    assert other_tasks() == []


def test_conf0_the_read_timeout_is_never_below_the_default_or_the_call_timeout(monkeypatch):
    monkeypatch.setattr(mc, "HTTP_READ_MARGIN_SECONDS", 30.0)
    assert mc._http_timeout(60).read == 300           # ordinary settings: unchanged
    assert mc._http_timeout(600).read == 630
    assert mc._http_timeout(3600).read == 3630
    assert mc._http_timeout(600).connect == 30


# =============================================================================
# conf1: a gateway status answering a ping is "cannot tell"
# =============================================================================


@pytest.mark.parametrize("status", [502, 503, 504])
async def test_conf1_a_gateway_status_answering_the_ping_is_unknown_and_cuts_nothing(status):
    server = HttpServer()
    manager = http_manager(server, ping_timeout=0.2)
    try:
        await manager.listing("web")
        server.ping_status = status
        running = asyncio.create_task(manager.call("web", "slow", {}))
        await asyncio.sleep(0.05)
        entry = entry_of(await manager.view())
        # Before the fix: connected True.
        assert entry["connected"] is None and entry["connect_error"] is None, entry
        assert entry_of(await manager.view(refresh=True))["connected"] is None
        listing = await manager.listing("web")                  # what a session create does
        assert "slow" in listing.listed_names
        result = await running
        assert (result.ok, result.text) == (True, "ran slow"), result.text
        assert server.initializes() == 1
        server.ping_status = None
        assert entry_of(await manager.view())["connected"] is True
    finally:
        await manager.close()
    assert other_tasks() == []
