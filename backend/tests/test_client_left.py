"""A client that leaves before its answer is complete (Phase 370).

On real connections: the app under uvicorn, a model server that writes until its
connection is closed, and a client that hangs up. Starlette's test client cannot
show this fault, because nothing cancels a response there."""

import asyncio
import json

import httpx
import pytest
import uvicorn

from app.lambda_api import MockLambdaClient
from app.local_runners import ManagedRunner
from app.main import create_app
from app.model_client import RealModelClient
from app.storage import MockStorage

from tests.conftest import make_settings, mock_connect_fn


class Model:
    """Never done with an answer. `closed` counts the clients that hung up."""

    def __init__(self):
        self.asked = self.closed = 0
        self.over = False               # the test is

    async def __call__(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = [int(line.split(b":")[1]) for line in head.split(b"\r\n")
                  if line.lower().startswith(b"content-length")]
        if not length:
            body = json.dumps({"data": [{"id": "org/m"}]}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                         b"connection: close\r\ncontent-length: %d\r\n\r\n" % len(body) + body)
            await writer.drain()
            return writer.close()
        asked = json.loads(await reader.readexactly(length[0]))
        self.asked += 1
        if asked.get("stream"):
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n")
        hung_up = asyncio.ensure_future(reader.read(1))
        while not hung_up.done() and not self.over:
            if asked.get("stream"):
                writer.write(b'data: {"choices": [{"index": 0, "delta": '
                             b'{"content": "word "}}]}\n\n')
            await asyncio.wait({hung_up}, timeout=0.02)
        self.closed += hung_up.done()
        hung_up.cancel()
        writer.close()


async def until(true) -> None:
    for _ in range(500):
        if true():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("not within five seconds")


@pytest.fixture
async def served(tmp_path, monkeypatch):
    model = Model()
    upstream = await asyncio.start_server(model, "127.0.0.1", 0)
    app = create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     storage_factory=lambda fs: MockStorage(), connect_fn=mock_connect_fn)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    running = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    app.state.local_runners._runners["lr_x"] = ManagedRunner(
        id="lr_x", engine="mlx", model="org/m", served_model="org/m", argv=[],
        port=upstream.sockets[0].getsockname()[1], context_length=None, started_at="")
    port = server.servers[0].sockets[0].getsockname()[1]

    # The same server as the model of a machine, through a pool like a tunnel's.
    class OnAMachine(RealModelClient):
        async def _http(self, port):
            return tunnel
    tunnel = httpx.AsyncClient(
        base_url="http://127.0.0.1:%d" % upstream.sockets[0].getsockname()[1])
    monkeypatch.setattr(app.state.dispatcher, "_pick_dispatchable", lambda: [])
    monkeypatch.setattr(app.state.orchestrator, "model_client_for",
                        lambda instance_id: OnAMachine(None))
    task = app.state.queue.enqueue(template="vllm-serve", parameters={"model_id": "org/m"})
    app.state.queue.mark_running(task, "i-1")

    async def ask_and_leave(path: str, stream: bool) -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        said = {"messages": [{"role": "user", "content": "hi"}]}
        routed = {"model": "local:mlx-lr_x/org/m", "stream": stream}
        body = json.dumps(
            {"tools": not stream, **said} if path.startswith("/instances") else
            {**routed, "input": "hi"} if path == "/v1/responses" else
            {**routed, "max_tokens": 100, "input": "hi", **said}).encode()
        before = model.asked
        writer.write(b"POST %s HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n"
                     b"content-length: %d\r\n\r\n" % (path.encode(), len(body)) + body)
        if stream:
            assert b"200 OK" in await reader.readuntil(b"word ")
        await until(lambda: model.asked > before)
        writer.close()

    yield app, model, ask_and_leave
    model.over = server.should_exit = True
    await running
    await tunnel.aclose()
    upstream.close()


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
async def test_the_model_stops_when_its_client_has_left(served, path, stream):
    app, model, ask_and_leave = served
    await ask_and_leave(path, stream)
    await until(lambda: model.closed == 1)
    db = app.state.orchestrator.db
    await until(lambda: db.list_proxy_requests())
    assert [r["error_code"] for r in db.list_proxy_requests()] == ["client_disconnected"]


@pytest.mark.parametrize("tools", [False, True])
async def test_stop_in_the_chat_on_a_machine_ends_the_answer(served, tools):
    """The panel's Stop button hangs up too. That route never had the fault:
    it closes its stream itself, without `abandon`."""
    _app, model, ask_and_leave = served
    await ask_and_leave("/instances/i-1/chat", not tools)
    await until(lambda: model.closed == 1)


async def test_clients_that_left_do_not_use_the_gateway_up(served):
    """32 connections to a local engine, and each one that left kept its own."""
    _app, model, ask_and_leave = served
    for _ in range(34):
        await ask_and_leave("/v1/chat/completions", True)
    await until(lambda: model.closed == 34)
