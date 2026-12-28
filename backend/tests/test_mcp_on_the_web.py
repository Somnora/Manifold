"""What Manifold says when an MCP server on the web refuses (Phase 361). The
answers are the ones that GitHub, Notion, Linear and DeepWiki gave in December
2026: they read "Client error '401 Unauthorized'" and "Session terminated"."""

import functools
import json

import httpx
import pytest

from app.harness import mcp_client as mc


async def why_not(answer, **entry) -> str:
    config = mc.load_mcp_config(json.dumps({"mcpServers": {
        "it": {"url": "https://it.example/mcp", **entry}}}), environ={"KEY": "gh-secret-12345"})
    servers = mc.McpClientManager(lambda: config, connector=functools.partial(
        mc.default_connector, http_transport=httpx.MockTransport(answer)))
    try:
        with pytest.raises(mc.McpServerUnavailable) as refused:
            await servers.listing("it")
        return refused.value.reason
    finally:
        await servers.close()


KEYED = {"headers": {"Authorization": "Bearer ${KEY}"}}


@pytest.mark.parametrize("status, body, entry, said", [
    (401, "", {}, "it wants a key or a login (HTTP 401): put its key under `headers`"),
    (401, "missing required Authorization header", {}, "It said: missing required Authorization"),
    (401, "", KEYED, "it did not accept what is under `headers` (HTTP 401)"),
    (400, "Authorization header is badly formatted", KEYED,
     "it answered HTTP 400 Bad Request. It said: Authorization header is badly formatted"),
    (404, "Not Found", {}, "there is no MCP server at this address (HTTP 404)"),
    (405, "Method Not Allowed", {}, "it does not speak Streamable HTTP at this address"),
])
async def test_a_refusal_says_what_to_do(status, body, entry, said):
    reason = await why_not(lambda request: httpx.Response(status, text=body), **entry)
    assert reason.startswith("could not connect: ") and said in reason
    assert "mozilla" not in reason and "HTTPStatusError" not in reason


async def test_a_key_in_the_answer_and_a_web_page_are_left_out():
    said = await why_not(lambda request: httpx.Response(403, text=f"no: {request.headers['authorization']}"),
                         **KEYED)
    assert "It said: no:" in said and "gh-secret" not in said
    assert (await why_not(lambda request: httpx.Response(502, html="<html>Bad gateway</html>"))
            ).endswith("it answered HTTP 502 Bad Gateway")


async def test_an_answer_that_never_ends_holds_nothing_up(monkeypatch):
    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            import asyncio
            while True:
                yield b"x"
                await asyncio.sleep(0.01)

    said = await why_not(lambda request: httpx.Response(500, stream=Endless()))
    assert said.endswith("it answered HTTP 500 Internal Server Error")


async def test_nobody_there():
    def gone(request):
        raise httpx.ConnectError("All connection attempts failed", request=request)

    assert "nothing answers at its address" in await why_not(gone)
