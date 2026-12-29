"""Pooled SSH tunnels (Phase 116): one forward and one HTTP client per
(instance, port), reused across requests and closed the moment the SSH
session they ride on ends. No leaked listeners, no leaked clients."""

import asyncio
import json
import os

import httpx
import pytest

from app.config import SSHSettings
from app.connections import (
    ConnectionState,
    ManagedConnection,
    TunnelPool,
    TunnelUnavailable,
)
from app.model_client import ModelClientError, RealModelClient, sse_events


class FakeListener:
    def __init__(self, port):
        self.port = port
        self.closed = False

    def get_port(self):
        return self.port

    def close(self):
        self.closed = True


class FakeSession:
    """An asyncssh connection as far as the pool and supervisor care."""
    _next_port = 41000

    def __init__(self, *, forward_error=None, gate=None):
        self._closed = asyncio.Event()
        self.forwards = []
        self.listeners = []
        self.forward_error = forward_error
        self.gate = gate              # an Event the forward waits on

    async def forward_local_port(self, lh, lp, rh, rp):
        if self.gate is not None:
            await self.gate.wait()
        if self.forward_error:
            raise self.forward_error
        self.forwards.append((lh, lp, rh, rp))
        FakeSession._next_port += 1
        listener = FakeListener(FakeSession._next_port)
        self.listeners.append(listener)
        return listener

    def close(self):
        self._closed.set()

    async def wait_closed(self):
        await self._closed.wait()


class Recorder:
    """A client factory that records what it built and what was closed."""

    def __init__(self, handler=None):
        self.clients = []
        self.handler = handler or (lambda request: httpx.Response(
            200, json={"object": "list", "data": [{"id": "m"}]}))

    def __call__(self, base_url):
        client = httpx.AsyncClient(
            base_url=base_url, transport=httpx.MockTransport(self.handler))
        self.clients.append(client)
        return client


async def connected(recorder=None, sessions=None):
    """A started ManagedConnection whose connect_fn hands out fake sessions."""
    sessions = sessions if sessions is not None else []

    async def connect():
        session = FakeSession()
        sessions.append(session)
        return session

    async def no_sleep(_):
        await asyncio.sleep(0)

    mc = ManagedConnection("10.0.0.5", SSHSettings(), connect_fn=connect,
                           sleep=no_sleep,
                           tunnel_client_factory=recorder or Recorder())
    mc.start()
    await until(lambda: mc.state == ConnectionState.CONNECTED)
    return mc, sessions


async def until(predicate, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_one_tunnel_per_port_is_reused():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    try:
        first = await mc.tunnels.client(8000)
        again = await mc.tunnels.client(8000)
        other = await mc.tunnels.client(8001)
        assert first is again and other is not first
        assert sessions[0].forwards == [
            ("127.0.0.1", 0, "127.0.0.1", 8000),
            ("127.0.0.1", 0, "127.0.0.1", 8001)]
        assert (mc.tunnels.opened, mc.tunnels.reused) == (2, 1)
        assert mc.tunnels.open_ports == [8000, 8001]
        # The client talks to the LOCAL end of the forward, loopback only.
        port = sessions[0].listeners[0].get_port()
        assert str(first.base_url) == f"http://127.0.0.1:{port}"
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_concurrent_first_requests_open_one_tunnel():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    try:
        gate = asyncio.Event()
        sessions[0].gate = gate
        tasks = [asyncio.create_task(mc.tunnels.client(8000))
                 for _ in range(20)]
        await asyncio.sleep(0.01)
        gate.set()
        clients = await asyncio.gather(*tasks)
        assert len({id(c) for c in clients}) == 1
        assert len(sessions[0].forwards) == 1 and len(recorder.clients) == 1
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_ssh_drop_closes_every_tunnel_and_the_next_request_reopens():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    try:
        old = await mc.tunnels.client(8000)
        await mc.tunnels.client(8001)
        sessions[0].close()                       # the link drops
        await until(lambda: len(sessions) == 2
                    and mc.state == ConnectionState.CONNECTED)
        assert all(l.closed for l in sessions[0].listeners)
        assert mc.tunnels.open_ports == []
        await mc.tunnels.aclose()                 # let the closes finish
        assert all(c.is_closed for c in recorder.clients)
        assert mc.tunnels.closed == 2
        new = await mc.tunnels.client(8000)       # rides the NEW session
        assert new is not old and not new.is_closed
        assert sessions[1].forwards == [("127.0.0.1", 0, "127.0.0.1", 8000)]
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_redial_also_ends_the_tunnels():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    try:
        await mc.tunnels.client(8000)
        mc.redial()
        # Nobody sends a command into the session that is being closed.
        assert mc.state == ConnectionState.RECONNECTING
        await until(lambda: len(sessions) == 2)
        assert sessions[0].listeners[0].closed
        assert mc.tunnels.open_ports == []
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_close_leaves_nothing_open():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    await mc.tunnels.client(8000)
    await mc.tunnels.client(9000)
    await mc.close()                              # terminate / shutdown
    assert all(l.closed for s in sessions for l in s.listeners)
    assert all(c.is_closed for c in recorder.clients)
    assert mc.tunnels.open_ports == []
    with pytest.raises(TunnelUnavailable, match="no SSH connection"):
        await mc.tunnels.client(8000)


@pytest.mark.asyncio
async def test_no_tunnel_while_disconnected_or_when_the_forward_is_refused():
    mc, sessions = await connected()
    try:
        sessions[0].forward_error = OSError("administratively prohibited")
        with pytest.raises(TunnelUnavailable, match="could not forward"):
            await mc.tunnels.client(8000)
        assert mc.tunnels.open_ports == [] and mc.tunnels.opened == 0
        mc.state = ConnectionState.RECONNECTING
        with pytest.raises(TunnelUnavailable, match="reconnecting"):
            await mc.tunnels.client(8000)
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_a_drop_while_the_forward_is_opening_leaks_no_listener():
    recorder = Recorder()
    mc, sessions = await connected(recorder)
    try:
        gate = asyncio.Event()
        sessions[0].gate = gate
        task = asyncio.create_task(mc.tunnels.client(8000))
        await asyncio.sleep(0.01)
        # The session ends before the forward comes back: its end-of-session
        # sweep finds nothing, so the late listener must be closed here.
        mc.state = ConnectionState.RECONNECTING
        gate.set()
        with pytest.raises(TunnelUnavailable, match="dropped while opening"):
            await task
        assert sessions[0].listeners[0].closed
        assert mc.tunnels.open_ports == [] and recorder.clients == []
    finally:
        mc.state = ConnectionState.CONNECTED
        await mc.close()


@pytest.mark.asyncio
async def test_a_tunnel_from_an_older_session_is_never_handed_out():
    """Second line of defence: even if no callback fired, a tunnel is only
    good for the session it was opened on."""

    class Bare:                       # a connection with no callbacks at all
        host = "10.0.0.6"
        state = ConnectionState.CONNECTED

        def __init__(self):
            self.session = FakeSession()

        def ssh_connection(self):
            return self.session

    bare = Bare()
    recorder = Recorder()
    pool = TunnelPool(bare, client_factory=recorder)
    old_session = bare.session
    old = await pool.client(8000)
    bare.session = FakeSession()                  # silently replaced
    new = await pool.client(8000)
    assert new is not old
    assert old_session.listeners[0].closed
    await pool.aclose()
    assert all(c.is_closed for c in recorder.clients)
    assert bare.session.listeners[0].closed


@pytest.mark.asyncio
async def test_disconnect_callbacks_fire_once_per_session_and_survive_errors():
    mc, sessions = await connected()
    seen = []

    def bad():
        raise RuntimeError("callback bug")

    mc.on_disconnect(bad)
    mc.on_disconnect(lambda: seen.append(len(sessions)))
    sessions[0].close()
    await until(lambda: len(sessions) == 2
                and mc.state == ConnectionState.CONNECTED)
    assert seen == [1]                 # fired for session 1, despite `bad`
    await mc.close()
    assert len(seen) >= 2              # and again when the connection closed


# -- RealModelClient over the pool ---------------------------------------------


def server(routes):
    """A model server as an httpx handler: {(method, path): fn(request)}."""
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        fn = routes.get((request.method, request.url.path))
        if fn is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return fn(request)

    return handler, calls


@pytest.mark.asyncio
async def test_real_client_reuses_one_tunnel_across_calls():
    handler, calls = server({
        ("GET", "/v1/models"): lambda r: httpx.Response(
            200, json={"object": "list", "data": [{"id": "served"}]}),
        ("POST", "/v1/chat/completions"): lambda r: httpx.Response(
            200, json={"choices": [{"message": {"content": "hi"}}],
                       "sent": json.loads(r.content)}),
    })
    mc, sessions = await connected(Recorder(handler))
    try:
        client = RealModelClient(mc)
        assert (await client.list_models(8000))["data"][0]["id"] == "served"
        for _ in range(5):
            out = await client.chat_completion(8000, {"model": "served",
                                                      "stream": True})
            assert out["sent"]["stream"] is False     # forced
        # A second client object for the same connection shares the pool.
        await RealModelClient(mc).model_info(8000)
        assert len(sessions[0].forwards) == 1
        assert mc.tunnels.opened == 1 and mc.tunnels.reused == 6
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_real_client_stream_yields_whole_sse_events():
    raw = (b'data: {"a": 1}\r\n\r\n'
           b': keep-alive\n\n'
           b'event: note\ndata: {"b": 2}\n\n\n\n'
           b'data: [DONE]')                        # never terminated
    handler, _ = server({("POST", "/v1/chat/completions"):
                         lambda r: httpx.Response(200, content=raw)})
    mc, _ = await connected(Recorder(handler))
    try:
        events = [e async for e in RealModelClient(mc).chat_stream(
            8000, {"model": "m"})]
        assert events == ['data: {"a": 1}\n\n', ': keep-alive\n\n',
                          'event: note\ndata: {"b": 2}\n\n',
                          'data: [DONE]\n\n']
        assert all(e.endswith("\n\n") and e.count("\n\n") == 1
                   for e in events)
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_real_client_errors_carry_the_servers_status_and_body():
    overflow = {"error": {"message": "This model's maximum context length "
                          "is 4096 tokens.", "type": "BadRequestError",
                          "code": 400}}
    handler, _ = server({
        ("POST", "/v1/chat/completions"):
            lambda r: httpx.Response(400, json=overflow)})
    mc, _ = await connected(Recorder(handler))
    try:
        client = RealModelClient(mc)
        with pytest.raises(ModelClientError) as exc:
            await client.chat_completion(8000, {"model": "m"})
        assert exc.value.status == 400
        assert json.loads(exc.value.body) == overflow
        assert "model returned 400" in str(exc.value)
        with pytest.raises(ModelClientError) as exc:
            async for _ in client.chat_stream(8000, {"model": "m"}):
                pass
        assert exc.value.status == 400
        with pytest.raises(ModelClientError) as exc:      # no such route
            await client.embeddings(8000, {"model": "m", "input": "x"})
        assert exc.value.status == 404
    finally:
        await mc.close()
    # With the connection gone there is no status: nothing answered.
    with pytest.raises(ModelClientError) as exc:
        await RealModelClient(mc).model_info(8000)
    assert exc.value.status is None
    assert "no SSH connection" in str(exc.value)


@pytest.mark.asyncio
async def test_real_client_transport_failure_has_no_status():
    def handler(request):
        raise httpx.ReadTimeout("", request=request)

    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).chat_completion(8000, {"model": "m"})
        assert exc.value.status is None
        assert "ReadTimeout" in str(exc.value)
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_tokenize_tries_each_engines_endpoint_and_never_counts_a_list():
    # vLLM / SGLang: POST /tokenize answers with a count.
    handler, calls = server({("POST", "/tokenize"): lambda r: httpx.Response(
        200, json={"count": 42, "max_model_len": 8192, "tokens": [1, 2]})})
    mc, _ = await connected(Recorder(handler))
    try:
        out = await RealModelClient(mc).tokenize(
            8000, {"model": "m", "messages": [{"role": "user",
                                               "content": "hi"}],
                   "max_tokens": 5})
        assert out == {"count": 42, "source": "/tokenize"}
    finally:
        await mc.close()

    # llama.cpp: /tokenize answers 200 with an EMPTY list for a chat body;
    # that is not zero tokens. Its chat counter is asked next.
    handler, calls = server({
        ("POST", "/tokenize"): lambda r: httpx.Response(
            200, json={"tokens": []}),
        ("POST", "/v1/chat/completions/input_tokens"):
            lambda r: httpx.Response(200, json={
                "object": "response.input_tokens", "input_tokens": 17}),
    })
    mc, _ = await connected(Recorder(handler))
    try:
        out = await RealModelClient(mc).tokenize(8000, {"messages": []})
        assert out == {"count": 17,
                       "source": "/v1/chat/completions/input_tokens"}
    finally:
        await mc.close()

    # Neither: unknown, said as an error - never a count of 0.
    handler, calls = server({})
    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).tokenize(8000, {"messages": []})
        assert exc.value.status == 501
    finally:
        await mc.close()

    # A real refusal (the prompt does not fit) is reported as itself.
    handler, calls = server({("POST", "/tokenize"): lambda r: httpx.Response(
        400, json={"error": {"message": "too long"}})})
    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).tokenize(8000, {"messages": []})
        assert exc.value.status == 400
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_metrics_text_and_its_failure():
    handler, _ = server({("GET", "/metrics"): lambda r: httpx.Response(
        200, text="vllm:num_requests_waiting 3.0\n")})
    mc, _ = await connected(Recorder(handler))
    try:
        text = await RealModelClient(mc).metrics_text(8000)
        assert "vllm:num_requests_waiting 3.0" in text
    finally:
        await mc.close()
    handler, _ = server({("GET", "/metrics"): lambda r: httpx.Response(
        501, json={"error": {"code": 501, "type": "not_supported_error"}})})
    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).metrics_text(8000)
        assert exc.value.status == 501
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_lora_load_speaks_each_engines_dialect():
    seen = []

    def vllm_load(request):
        seen.append(("vllm", json.loads(request.content),
                     request.headers.get("authorization")))
        return httpx.Response(
            200, text="Success: LoRA adapter 'coder' added successfully.")

    def sglang_load(request):
        seen.append(("sglang", json.loads(request.content),
                     request.headers.get("authorization")))
        return httpx.Response(200, json={
            "success": True, "error_message": "",
            "loaded_adapters": {"coder": "/data/outputs/coder"}})

    handler, calls = server({
        ("POST", "/v1/load_lora_adapter"): vllm_load,
        ("POST", "/load_lora_adapter"): sglang_load,
        ("POST", "/v1/unload_lora_adapter"): lambda r: httpx.Response(
            404, json={"error": {"message": "The lora adapter 'x' cannot "
                                 "be found.", "type": "NotFoundError",
                                 "code": 404}}),
        ("POST", "/unload_lora_adapter"): lambda r: httpx.Response(
            400, json={"success": False, "error_message":
                       "LoRA with name x does not exist."}),
    })
    mc, _ = await connected(Recorder(handler))
    try:
        client = RealModelClient(mc)
        out = await client.load_lora_adapter(8000, "coder",
                                             "/data/outputs/coder")
        assert out == {"engine": "vllm", "lora_name": "coder",
                       "detail": "Success: LoRA adapter 'coder' added "
                                 "successfully."}
        out = await client.load_lora_adapter(
            8000, "coder", "/data/outputs/coder", engine="sglang")
        assert out == {"engine": "sglang", "lora_name": "coder",
                       "loaded_adapters": {"coder": "/data/outputs/coder"}}
        body = {"lora_name": "coder", "lora_path": "/data/outputs/coder"}
        # vLLM keeps computed prompts under the path, SGLang does not.
        assert seen[0][1]["lora_path"] != "/data/outputs/coder"
        seen[0][1]["lora_path"] = os.path.normpath(seen[0][1]["lora_path"])
        assert seen == [("vllm", body, None),
                        ("sglang", body, "Bearer manifold-loopback")]
        with pytest.raises(ModelClientError) as exc:
            await client.unload_lora_adapter(8000, "x")
        assert exc.value.status == 404
        with pytest.raises(ModelClientError) as exc:
            await client.unload_lora_adapter(8000, "x", engine="sglang")
        assert exc.value.status == 400 and "does not exist" in exc.value.body
        with pytest.raises(ModelClientError) as exc:
            await client.load_lora_adapter(8000, "coder", "/data/outputs/c",
                                           engine="llamacpp")
        assert exc.value.status == 409
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_a_refused_load_names_the_path_as_it_was_given():
    def no_such_adapter(request):
        path = json.loads(request.content)["lora_path"]
        return httpx.Response(404, json={"error": {
            "message": f"Loading lora coder failed: No adapter found for "
                       f"{path}", "type": "NotFoundError", "code": 404}})

    handler, _ = server({("POST", "/v1/load_lora_adapter"): no_such_adapter})
    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).load_lora_adapter(
                8000, "coder", "/data/outputs/coder")
        assert json.loads(exc.value.body)["error"]["message"].endswith(
            "No adapter found for /data/outputs/coder")
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_sglang_200_without_success_is_not_a_success():
    handler, _ = server({("POST", "/load_lora_adapter"):
                         lambda r: httpx.Response(200, json={
                             "success": False,
                             "error_message": "already loaded"})})
    mc, _ = await connected(Recorder(handler))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).load_lora_adapter(
                8000, "a", "/data/outputs/a", engine="sglang")
        assert exc.value.status == 502 and "already loaded" in exc.value.body
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_sse_events_regroups_lines():
    async def lines(items):
        for item in items:
            yield item

    out = [e async for e in sse_events(lines(
        ["", "data: 1", "", "", "event: x", "data: 2", "", "data: 3"]))]
    assert out == ["data: 1\n\n", "event: x\ndata: 2\n\n", "data: 3\n\n"]
    assert [e async for e in sse_events(lines([]))] == []


# -- Phase 116 review, second round -------------------------------------------------


def completion(content, finish, key="message"):
    return {"choices": [{"index": 0, key: {"content": content},
                         "finish_reason": finish}]}


@pytest.mark.asyncio
async def test_a_server_that_is_stopped_did_not_answer():
    """vLLM ends the answers it is working on with 200 and `abort`. A session
    took the half for the whole, and the run was "completed" (Phase 334)."""
    whole = 'He wrote "abort" and left.'
    stream = "".join(f"data: {json.dumps(completion(*c, key='delta'))}\n\n" for c in (
        (whole, None), ("half", "abort"))) + "data: [DONE]\n\n"

    def answer(request):
        if json.loads(request.content)["stream"]:
            return httpx.Response(200, content=stream.encode())
        return httpx.Response(200, json=completion("half", "abort"))

    handler, _ = server({("POST", "/v1/chat/completions"): answer})
    mc, _ = await connected(Recorder(handler))
    try:
        client, got = RealModelClient(mc), []
        with pytest.raises(ModelClientError, match="being stopped") as exc:
            async for event in client.chat_stream(8000, {"model": "m"}):
                got.append(event)
        # The request ran, so nobody may send it somewhere else by itself.
        assert exc.value.unreachable is False
        assert len(got) == 1 and json.dumps(whole) in got[0]
        with pytest.raises(ModelClientError, match="being stopped"):
            await client.chat_completion(8000, {"model": "m"})
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_only_a_newline_ends_a_stream_line():
    """U+2028, U+2029 and U+0085 are legal inside a JSON string and model
    servers write them raw. A line splitter that breaks there cuts the
    chunk in two and it is silently lost."""
    text = "line one line two para\u0085next"
    chunk = json.dumps({"choices": [{"index": 0, "delta": {"content": text},
                                     "finish_reason": None}]},
                       ensure_ascii=False)
    raw = (f"data: {chunk}\r\n\r\ndata: [DONE]\n\n").encode()
    handler, _ = server({("POST", "/v1/chat/completions"):
                         lambda r: httpx.Response(200, content=raw)})
    mc, _ = await connected(Recorder(handler))
    try:
        events = [e async for e in RealModelClient(mc).chat_stream(
            8000, {"model": "m"})]
    finally:
        await mc.close()
    assert len(events) == 2 and events[1] == "data: [DONE]\n\n"
    from app.gateway_middleware import sse_data
    got = json.loads(sse_data(events[0]))
    assert got["choices"][0]["delta"]["content"] == text


@pytest.mark.asyncio
async def test_a_multibyte_character_split_across_packets_survives():
    from app.model_client import sse_lines

    class Body:
        async def aiter_bytes(self):
            data = 'data: {"t": "héllo ✓"}\n\n'.encode()
            for i in range(0, len(data), 3):      # cuts inside é and ✓
                yield data[i:i + 3]

    assert [line async for line in sse_lines(Body())] == [
        'data: {"t": "héllo ✓"}', ""]


class RefusingSession(FakeSession):
    """A session whose instance refuses the model port (server down)."""
    refuses = True

    async def open_connection(self, host, port):
        import asyncssh
        if self.refuses:
            raise asyncssh.ChannelOpenError(2, "Connection refused")

        class Writer:
            def close(self):
                pass
        return object(), Writer()


async def connected_refusing(handler, *, refuses=True):
    sessions = []

    async def connect():
        session = RefusingSession()
        session.refuses = refuses
        sessions.append(session)
        return session

    async def no_sleep(_):
        await asyncio.sleep(0)

    mc = ManagedConnection("10.0.0.5", SSHSettings(), connect_fn=connect,
                           sleep=no_sleep,
                           tunnel_client_factory=Recorder(handler))
    mc.start()
    await until(lambda: mc.state == ConnectionState.CONNECTED)
    return mc


def disconnects(request):
    raise httpx.RemoteProtocolError(
        "Server disconnected without sending a response.", request=request)


@pytest.mark.asyncio
async def test_a_dead_server_behind_the_tunnel_is_unreachable_so_failover_works():
    """Through a port forward a refused port looks like a dropped
    connection: the local end accepts, then closes. Asked directly, the
    instance says the port is refused, and THAT request was never run."""
    mc = await connected_refusing(disconnects)
    try:
        client = RealModelClient(mc)
        with pytest.raises(ModelClientError) as exc:
            await client.chat_completion(8000, {"model": "m"})
        assert exc.value.unreachable is True and exc.value.status is None
        with pytest.raises(ModelClientError) as exc:
            async for _ in client.chat_stream(8000, {"model": "m"}):
                pass
        assert exc.value.unreachable is True
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_a_request_that_may_have_run_is_never_called_unreachable(
        monkeypatch):
    # The server is still listening: the connection died for another
    # reason, and the request may have been processed.
    mc = await connected_refusing(disconnects, refuses=False)
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).chat_completion(8000, {"model": "m"})
        assert exc.value.unreachable is False
    finally:
        await mc.close()

    # The port is refused NOW, but the request ran for a while first: it
    # may be what killed the server.
    import app.model_client as module
    monkeypatch.setattr(module, "FAST_FAIL_SECONDS", 0.0)
    mc = await connected_refusing(disconnects)
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).chat_completion(8000, {"model": "m"})
        assert exc.value.unreachable is False
    finally:
        await mc.close()

    # A read timeout is never "unreachable", whatever the port says.
    def times_out(request):
        raise httpx.ReadTimeout("", request=request)

    monkeypatch.setattr(module, "FAST_FAIL_SECONDS", 1.0)
    mc = await connected_refusing(times_out)
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).chat_completion(8000, {"model": "m"})
        assert exc.value.unreachable is False
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_no_tunnel_and_refused_connects_are_unreachable():
    mc, _ = await connected()
    await mc.close()
    with pytest.raises(ModelClientError) as exc:
        await RealModelClient(mc).chat_completion(8000, {"model": "m"})
    assert exc.value.unreachable is True

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    mc, _ = await connected(Recorder(refused))
    try:
        with pytest.raises(ModelClientError) as exc:
            await RealModelClient(mc).chat_completion(8000, {"model": "m"})
        assert exc.value.unreachable is True
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_a_body_that_cannot_be_json_is_the_clients_400_not_a_crash():
    handler, calls = server({})
    mc, _ = await connected(Recorder(handler))
    try:
        client = RealModelClient(mc)
        lone = {"model": "m", "messages": [
            {"role": "user", "content": "cut mid-emoji \ud83d"}]}
        with pytest.raises(ModelClientError) as exc:
            await client.chat_completion(8000, lone)
        assert exc.value.status == 400 and exc.value.unreachable is False
        assert "could not be encoded" in str(exc.value)
        with pytest.raises(ModelClientError) as exc:
            async for _ in client.chat_stream(8000, lone):
                pass
        assert exc.value.status == 400
        with pytest.raises(ModelClientError) as exc:
            await client.chat_completion(8000, {"temperature": float("nan")})
        assert exc.value.status == 400
        assert calls == []                      # nothing was ever sent
    finally:
        await mc.close()


@pytest.mark.asyncio
async def test_disconnect_fires_once_per_session_and_never_without_one():
    fired = []
    mc = ManagedConnection("10.0.0.5", SSHSettings(),
                           connect_fn=lambda: None)
    mc.on_disconnect(lambda: fired.append("x"))
    await mc.close()                   # never connected: nothing ended
    assert fired == []

    mc, sessions = await connected()
    mc.on_disconnect(lambda: fired.append("y"))
    await mc.close()
    await mc.close()                   # a second close ends nothing new
    assert fired == ["y"]
