"""Phase 116 transport contracts outside the tunnel pool: SSE framing in
every streaming client, the faithful mock model server, and adapter
loading in the subagent engine."""

import json
import os

import httpx
import pytest

import app.brains  # noqa: F401  (patched below through its httpx)
from app.brains import ExternalBrainClient
from app.connections import ConnectionState, TunnelPool
from app.model_client import (
    MockModelClient,
    ModelClient,
    ModelClientError,
    upstream_error_message,
)
from app.subagent_engine import LocalSubagentEngine, SubagentEndpoint

_RealAsyncClient = httpx.AsyncClient

RAW_STREAM = (b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
              b'data: {"choices":[{"delta":{"content":"b"}}]}\r\n\r\n'
              b': ping\n\n'
              b'data: [DONE]\n\n')
WHOLE_EVENTS = ['data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"b"}}]}\n\n',
                ': ping\n\n',
                'data: [DONE]\n\n']


def patch_httpx(monkeypatch, handler):
    """Every httpx.AsyncClient built while patched talks to `handler`."""
    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return _RealAsyncClient(*args, transport=httpx.MockTransport(handler),
                                **kwargs)
    monkeypatch.setattr(httpx, "AsyncClient", factory)


# -- SSE framing: every streaming client yields whole events -------------------


@pytest.mark.asyncio
async def test_external_brain_stream_yields_whole_events(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, content=RAW_STREAM)

    patch_httpx(monkeypatch, handler)
    brain = ExternalBrainClient("http://127.0.0.1:11434/v1")
    events = [e async for e in brain.chat_stream(0, {"model": "m"})]
    assert events == WHOLE_EVENTS
    assert seen == [("/v1/chat/completions", {"model": "m", "stream": True})]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_half_an_answer_of_a_server_elsewhere_is_an_error(monkeypatch, stream):
    """A vLLM server that somebody registered ends as ours do (Phase 334)."""
    half = {"choices": [{"index": 0, "finish_reason": "abort",
                         "delta" if stream else "message": {"content": "half"}}]}
    text = json.dumps(half)
    patch_httpx(monkeypatch, lambda request: httpx.Response(
        200, content=(f"data: {text}\n\n" if stream else text).encode()))
    brain = ExternalBrainClient("http://127.0.0.1:11434/v1")
    with pytest.raises(ModelClientError, match="being stopped"):
        if stream:
            async for _ in brain.chat_stream(0, {"model": "m"}):
                pass
        else:
            await brain.chat_completion(0, {"model": "m"})


@pytest.mark.asyncio
async def test_subagent_local_stream_yields_whole_events(monkeypatch):
    patch_httpx(monkeypatch,
                lambda request: httpx.Response(200, content=RAW_STREAM))
    engine = LocalSubagentEngine()
    endpoint = SubagentEndpoint(key="k", url="http://127.0.0.1:1234")
    events = [e async for e in engine._stream_local(endpoint, {"model": "m"})]
    assert events == WHOLE_EVENTS


@pytest.mark.asyncio
async def test_external_brain_errors_carry_status_and_body(monkeypatch):
    patch_httpx(monkeypatch, lambda request: httpx.Response(
        404, json={"error": {"message": "model 'x' not found"}}))
    brain = ExternalBrainClient("http://127.0.0.1:11434/v1")
    for call in (brain.chat_completion(0, {"model": "x"}),
                 brain.embeddings(0, {"model": "x", "input": "hi"}),
                 brain.model_info(0)):
        with pytest.raises(ModelClientError) as exc:
            await call
        assert exc.value.status == 404
        assert upstream_error_message(exc.value.body) == "model 'x' not found"
    with pytest.raises(ModelClientError) as exc:
        async for _ in brain.chat_stream(0, {"model": "x"}):
            pass
    assert exc.value.status == 404


@pytest.mark.asyncio
async def test_external_brain_embeddings_and_models(monkeypatch):
    def handler(request):
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1]}]})
        return httpx.Response(200, json={"object": "list",
                                         "data": [{"id": "nomic"}]})

    patch_httpx(monkeypatch, handler)
    brain = ExternalBrainClient("http://127.0.0.1:11434/v1")
    out = await brain.embeddings(0, {"model": "nomic", "input": "hi"})
    assert out["data"][0]["embedding"] == [0.1]
    assert (await brain.model_info(0))["data"][0]["id"] == "nomic"


@pytest.mark.parametrize("body,expected", [
    ('{"error": {"message": "too long", "type": "BadRequestError"}}', "too long"),
    ('{"error": "Unauthorized"}', "Unauthorized"),
    ('{"detail": "Not Found"}', "Not Found"),
    ('{"success": false, "error_message": "already loaded"}', "already loaded"),
    ("plain text failure\n", "plain text failure"),
    ('{"weird": 1}', '{"weird": 1}'),
    ("", None), ("   ", None), (None, None),
])
def test_upstream_error_message(body, expected):
    assert upstream_error_message(body) == expected


# -- the interface stays small for simple clients --------------------------------


@pytest.mark.asyncio
async def test_new_calls_are_optional_for_a_minimal_client():
    class Minimal(ModelClient):
        async def model_info(self, port):
            return {"object": "list", "data": [{"id": "x"}]}

        def chat_stream(self, port, payload):
            raise NotImplementedError

        async def chat_completion(self, port, payload):
            return {}

    client = Minimal()
    assert (await client.list_models(1))["data"][0]["id"] == "x"
    for call in (client.embeddings(1, {}), client.tokenize(1, {}),
                 client.metrics_text(1),
                 client.load_lora_adapter(1, "a", "/data/outputs/a"),
                 client.unload_lora_adapter(1, "a")):
        with pytest.raises(ModelClientError) as exc:
            await call
        assert exc.value.status == 501


def test_dead_subagent_model_client_is_gone():
    import app.model_client as module
    assert not hasattr(module, "SubagentModelClient")


# -- the mock is a faithful server ------------------------------------------------


def parse(events):
    assert all(e.endswith("\n\n") and e.count("\n\n") == 1 for e in events)
    assert events[-1] == "data: [DONE]\n\n"
    return [json.loads(e[len("data: "):]) for e in events[:-1]]


@pytest.mark.asyncio
async def test_mock_stream_ends_with_a_finish_chunk_and_optional_usage():
    mock = MockModelClient()
    payload = {"model": "served", "messages": [
        {"role": "user", "content": "one two three"}]}
    chunks = parse([e async for e in mock.chat_stream(8000, payload)])
    assert "".join(c["choices"][0]["delta"].get("content", "")
                   for c in chunks) == "Mock reply to: one two three"
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {},
                                        "finish_reason": "stop"}
    assert all("usage" not in c for c in chunks)
    assert chunks[0]["model"] == "served"

    with_usage = {**payload, "stream_options": {"include_usage": True}}
    chunks = parse([e async for e in mock.chat_stream(8000, with_usage)])
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 8, "completion_tokens": 6,
                                   "total_tokens": 14}
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_mock_completion_counts_its_usage():
    mock = MockModelClient()
    out = await mock.chat_completion(8000, {"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "hello there"}]}]})
    assert out["choices"][0]["message"]["content"] == \
        "Mock reply to: hello there"
    assert out["usage"] == {"prompt_tokens": 14, "completion_tokens": 5,
                            "total_tokens": 19}


@pytest.mark.asyncio
async def test_mock_scripted_reply_streams_reasoning_text_and_tool_calls():
    mock = MockModelClient()
    spec = dict(
        reasoning="think first", content="Reading both.",
        tool_calls=[{"id": "c1", "name": "Read",
                     "arguments": {"file_path": "a"}},
                    {"name": "Bash", "arguments": '{"command": "ls"}'}],
        usage={"prompt_tokens": 100, "completion_tokens": 9,
               "total_tokens": 109,
               "prompt_tokens_details": {"cached_tokens": 80}})
    mock.queue_reply(**spec)
    payload = {"model": "m", "messages": [{"role": "user", "content": "go"}],
               "tools": [{"type": "function", "function": {"name": "Read"}}],
               "stream_options": {"include_usage": True}}
    chunks = parse([e async for e in mock.chat_stream(8000, payload)])
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == \
        "think first"
    assert "".join(d.get("content", "") for d in deltas) == "Reading both."
    calls = {}
    for d in deltas:
        for tc in d.get("tool_calls", []):
            entry = calls.setdefault(tc["index"], {"args": ""})
            entry.update({k: tc[k] for k in ("id",) if k in tc})
            fn = tc["function"]
            if "name" in fn:
                entry["name"] = fn["name"]
            entry["args"] += fn.get("arguments", "")
    assert calls == {
        0: {"id": "c1", "name": "Read", "args": '{"file_path": "a"}'},
        1: {"id": "call_mock_1", "name": "Bash", "args": '{"command": "ls"}'}}
    finish = [c for c in chunks if c["choices"]][-1]["choices"][0]
    assert finish["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 80}
    assert mock.tool_requests[-1]["payload"] is payload

    # The same script, not streamed, is the same message.
    mock.queue_reply(**spec)
    body = await mock.chat_completion(8000, payload)
    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == "think first"
    assert message["content"] == "Reading both."
    assert [c["function"]["name"] for c in message["tool_calls"]] == [
        "Read", "Bash"]
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["usage"]["prompt_tokens"] == 100


@pytest.mark.asyncio
async def test_mock_queued_error_fails_the_next_request_only():
    mock = MockModelClient()
    mock.queue_error("model returned 400: too long", status=400,
                     body='{"error": {"message": "too long"}}')
    with pytest.raises(ModelClientError) as exc:
        await mock.chat_completion(8000, {"messages": []})
    assert exc.value.status == 400
    assert (await mock.chat_completion(8000, {"messages": []}))["choices"]


@pytest.mark.asyncio
async def test_mock_lists_what_the_app_says_is_served_plus_loaded_adapters():
    mock = MockModelClient()
    assert (await mock.model_info(8000))["data"] == [
        {"id": "mock/llama-3-8b", "object": "model"}]
    mock.bind_registry(lambda port: ["Qwen/Qwen3-8B"] if port == 8000 else [])
    assert mock.served_ids(8000) == ["Qwen/Qwen3-8B"]
    assert mock.served_ids(9000) == ["mock/llama-3-8b"]     # nothing known

    await mock.load_lora_adapter(8000, "coder", "/data/outputs/coder")
    listing = await mock.list_models(8000)
    assert listing["data"] == [
        {"id": "Qwen/Qwen3-8B", "object": "model"},
        {"id": "coder", "object": "model", "root": "/data/outputs/coder",
         "parent": "Qwen/Qwen3-8B", "max_model_len": None}]
    with pytest.raises(ModelClientError) as exc:           # like vLLM: 400
        await mock.load_lora_adapter(8000, "coder", "/data/outputs/coder")
    assert exc.value.status == 400
    await mock.unload_lora_adapter(8000, "coder")
    assert mock.served_ids(8000) == ["Qwen/Qwen3-8B"]
    with pytest.raises(ModelClientError) as exc:
        await mock.unload_lora_adapter(8000, "coder")
    assert exc.value.status == 404

    # A model_id given to the constructor is what the test asked for.
    pinned = MockModelClient("my/model")
    pinned.bind_registry(lambda port: ["something/else"])
    assert pinned.served_ids(8000) == ["my/model"]


@pytest.mark.asyncio
async def test_mock_embeddings_tokenize_and_metrics():
    mock = MockModelClient()
    out = await mock.embeddings(8000, {"model": "e", "input": ["a b", "c"]})
    assert [d["index"] for d in out["data"]] == [0, 1]
    assert len(out["data"][0]["embedding"]) == 8
    assert out["usage"] == {"prompt_tokens": 3, "total_tokens": 3}
    again = await mock.embeddings(8000, {"model": "e", "input": "a b"})
    assert again["data"][0]["embedding"] == out["data"][0]["embedding"]

    count = await mock.tokenize(8000, {"messages": [
        {"role": "user", "content": "one two three"}]})
    # Counted like chat usage's prompt_tokens (estimate_tokens), round 16.
    assert count == {"count": 8, "source": "/tokenize"}
    mock.tokenize_supported = False
    with pytest.raises(ModelClientError) as exc:
        await mock.tokenize(8000, {"messages": []})
    assert exc.value.status == 501

    mock.load.update(running=2, waiting=5, kv_usage=0.93)
    page = await mock.metrics_text(8000)
    assert "vllm:num_requests_waiting" in page and " 5.0" in page
    assert " 0.93" in page
    mock.metrics_error = ModelClientError("metrics page not readable",
                                          status=501)
    with pytest.raises(ModelClientError):
        await mock.metrics_text(8000)


# -- adapter loading in the subagent engine ----------------------------------------


class FakeListener:
    closed = False

    def get_port(self):
        return 50123

    def close(self):
        self.closed = True


class FakeConnection:
    host = "10.0.0.9"
    state = ConnectionState.CONNECTED

    def __init__(self, handler):
        self.forwards = []
        self.tunnels = TunnelPool(self, client_factory=lambda base: (
            _RealAsyncClient(base_url=base,
                             transport=httpx.MockTransport(handler))))

    def ssh_connection(self):
        return self

    async def forward_local_port(self, lh, lp, rh, rp):
        self.forwards.append((lh, lp, rh, rp))
        return FakeListener()


def same_folder(body):
    """vLLM is sent the path in a spelling of its own for each load."""
    return {**body, "lora_path": os.path.normpath(body["lora_path"])}


def model_server(*, loaded=(), engine="vllm"):
    """A model server that lists `loaded` adapters and accepts loads in
    one engine's dialect only."""
    state = {"loaded": list(loaded), "calls": []}

    def handler(request):
        path = request.url.path
        state["calls"].append((request.method, path))
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "base"}] + [{"id": n, "parent": "base"}
                                   for n in state["loaded"]]})
        body = json.loads(request.content) if request.content else {}
        if path == "/v1/load_lora_adapter" and engine == "vllm":
            state["loaded"].append(body["lora_name"])
            state["body"] = body
            return httpx.Response(200, text="Success")
        if path == "/load_lora_adapter" and engine == "sglang":
            state["loaded"].append(body["lora_name"])
            state["body"] = body
            state["auth"] = request.headers.get("authorization")
            return httpx.Response(200, json={"success": True,
                                             "loaded_adapters": {}})
        if path == "/v1/chat/completions":
            return httpx.Response(200, json={"sent_model": body["model"]})
        return httpx.Response(404, json={"detail": "Not Found"})

    return handler, state


@pytest.mark.asyncio
async def test_adapter_is_loaded_over_the_ssh_forward_with_its_real_path():
    handler, state = model_server()
    conn = FakeConnection(handler)
    engine = LocalSubagentEngine()
    engine.register_endpoint("base", connection=conn, remote_port=8000,
                             key="i-1:8000")
    engine.set_lora_adapter("base", "coder", "/data/outputs/coder")
    out = await engine.dispatch("base", {"messages": []})
    assert out == {"sent_model": "coder"}
    # The body is vLLM's: the NAME and the real PATH, never name-as-path.
    assert same_folder(state["body"]) == {"lora_name": "coder",
                                          "lora_path": "/data/outputs/coder"}
    assert ("POST", "/v1/load_lora_adapter") in state["calls"]
    assert conn.forwards == [("127.0.0.1", 0, "127.0.0.1", 8000)]   # pooled
    # Second dispatch: known loaded, no second load.
    await engine.dispatch("base", {"messages": []})
    assert state["calls"].count(("POST", "/v1/load_lora_adapter")) == 1


@pytest.mark.asyncio
async def test_an_adapter_the_server_already_lists_is_not_loaded_again():
    handler, state = model_server(loaded=["coder"])
    conn = FakeConnection(handler)
    engine = LocalSubagentEngine()
    endpoint = SubagentEndpoint(key="i-1:8000", connection=conn,
                                remote_port=8000)
    assert await engine.ensure_adapter_loaded(endpoint, "coder") is True
    assert not any("load_lora" in path for _, path in state["calls"])


@pytest.mark.asyncio
async def test_sglang_dialect_is_found_and_names_the_adapter_its_way():
    handler, state = model_server(engine="sglang")
    conn = FakeConnection(handler)
    engine = LocalSubagentEngine()
    # Engine unknown: vLLM's endpoint 404s, SGLang's answers.
    endpoint = SubagentEndpoint(key="i-2:30000", connection=conn,
                                remote_port=30000)
    assert await engine.ensure_adapter_loaded(
        endpoint, "coder", "/data/models/coder") is True
    assert state["auth"] == "Bearer manifold-loopback"
    # Engine known: requests name the adapter "<base>:<adapter>".
    engine.register_endpoint("base", connection=conn, remote_port=30000,
                             key="i-2:30000", engine="sglang")
    engine.set_lora_adapter("base", "coder")
    assert await engine.dispatch("base", {"messages": []}) == {
        "sent_model": "base:coder"}


@pytest.mark.asyncio
@pytest.mark.parametrize("name,path", [
    ("coder", None),                          # no path known: nothing to load
    ("coder", "/etc/passwd"),                 # outside the jail
    ("coder", "/data/outputs/../../root"),
    ("coder", "coder"),                       # the old bug: name as path
    ("bad name!", "/data/outputs/x"),
])
async def test_nothing_is_loaded_without_a_valid_name_and_jailed_path(
        name, path):
    handler, state = model_server()
    conn = FakeConnection(handler)
    engine = LocalSubagentEngine()
    endpoint = SubagentEndpoint(key="i-1:8000", connection=conn,
                                remote_port=8000)
    assert await engine.ensure_adapter_loaded(endpoint, name, path) is False
    assert not any("load_lora" in p for _, p in state["calls"])


def test_set_lora_adapter_refuses_a_path_outside_the_jail():
    engine = LocalSubagentEngine()
    with pytest.raises(ValueError):
        engine.set_lora_adapter("base", "coder", "/home/ubuntu/adapter")
    with pytest.raises(ValueError):
        engine.set_lora_adapter("base", "no spaces allowed")
    assert engine.adapters == {} and engine.adapter_paths == {}


@pytest.mark.asyncio
async def test_local_endpoint_uses_the_same_load_route(monkeypatch):
    handler, state = model_server()
    patch_httpx(monkeypatch, handler)
    engine = LocalSubagentEngine()
    endpoint = SubagentEndpoint(key="http://127.0.0.1:8000",
                                url="http://127.0.0.1:8000")
    assert await engine.ensure_adapter_loaded(
        endpoint, "coder", "/data/outputs/coder") is True
    assert state["body"]["lora_path"] != "/data/outputs/coder"
    assert same_folder(state["body"]) == {"lora_name": "coder",
                                          "lora_path": "/data/outputs/coder"}


def test_deregistering_an_endpoint_forgets_what_was_loaded_on_it():
    engine = LocalSubagentEngine()
    engine.register_endpoint("m", url="http://a", key="a")
    engine.loaded_adapters.update({("a", "x"), ("b", "x")})
    engine.deregister_endpoint("m", "a")
    assert engine.loaded_adapters == {("b", "x")}


# -- Phase 116 review, second round -------------------------------------------------


@pytest.mark.asyncio
async def test_mock_answers_a_tool_result_instead_of_calling_again():
    """An agent pointed at mock mode must be able to finish a turn."""
    mock = MockModelClient()
    tools = [{"type": "function", "function": {"name": "clock"}}]
    first = await mock.chat_completion(8000, {
        "tools": tools, "messages": [{"role": "user", "content": "time?"}]})
    call = first["choices"][0]["message"]["tool_calls"][0]
    second = await mock.chat_completion(8000, {"tools": tools, "messages": [
        {"role": "user", "content": "time?"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "12:00"}]})
    message = second["choices"][0]["message"]
    assert "tool_calls" not in message
    assert "12:00" in message["content"]
    assert second["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_a_scoped_mock_is_one_instances_server():
    mock = MockModelClient()
    serving = {("i-a", 8080): ["model/a"], ("i-b", 8080): ["model/b"]}
    lookup = lambda instance, port: serving.get((instance, port), [])  # noqa
    a = mock.scoped(lambda: "i-a", lookup)
    b = mock.scoped(lambda: "i-b", lookup)
    assert [m["id"] for m in (await a.model_info(8080))["data"]] == ["model/a"]
    assert [m["id"] for m in (await b.model_info(8080))["data"]] == ["model/b"]
    # An adapter loaded on one instance is not on the other.
    await a.load_lora_adapter(8080, "coder", "/data/outputs/coder")
    assert a.served_ids(8080) == ["model/a", "coder"]
    assert b.served_ids(8080) == ["model/b"]
    assert "model/a" in await a.metrics_text(8080)
    # Scripting and inspection are the shared mock's.
    a.queue_reply(content="scripted")
    out = await b.chat_completion(8080, {"messages": []})
    assert out["choices"][0]["message"]["content"] == "scripted"
    assert a.requests is mock.requests and len(mock.lora_calls) == 1
    mock.tokenize_supported = False
    with pytest.raises(ModelClientError):
        await a.tokenize(8080, {"messages": []})


@pytest.mark.asyncio
async def test_the_subagent_engine_learns_sglang_from_the_server():
    """The dispatcher registers endpoints without saying which engine they
    run. SGLang signs its model list, and names adapters its own way."""
    state = {"calls": []}

    def handler(request):
        path = request.url.path
        state["calls"].append(path)
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "base", "owned_by": "sglang"},
                {"id": "coder", "owned_by": "sglang", "parent": "base"}]})
        body = json.loads(request.content)
        return httpx.Response(200, json={"sent_model": body["model"]})

    conn = FakeConnection(handler)
    engine = LocalSubagentEngine()
    engine.register_endpoint("base", connection=conn, remote_port=30000,
                             key="i-2:30000")            # no engine given
    engine.set_lora_adapter("base", "coder")
    assert await engine.dispatch("base", {"messages": []}) == {
        "sent_model": "base:coder"}
    assert engine.endpoints["base"][0].engine == "sglang"
