"""The /v1 gateway end to end (Phase 116), through the real app wiring
against the mock model server: OpenAI Chat, Anthropic Messages (the shapes
Claude Code sends), OpenAI Responses (the shapes Codex and the Agents SDK
send), embeddings, LoRA routing and loading, the reliability middleware,
truthful telemetry, and who may call what."""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_client import ModelClientError
from tests.conftest import make_settings, mock_connect_fn
from tests.test_openai_proxy import serve_model
from tests.test_gateway_anthropic import (
    accumulate,
    claude_code_request,
    parse as parse_anthropic,
)
from tests.test_gateway_responses import codex_request

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def sse(text: str) -> list[str]:
    """A response body as whole SSE events, comments dropped."""
    return [block + "\n\n" for block in text.split("\n\n")
            if block.strip() and not block.startswith(":")]


def data_events(text: str) -> list[dict]:
    out = []
    for block in sse(text):
        line = [l for l in block.splitlines() if l.startswith("data: ")][0]
        if line != "data: [DONE]":
            out.append(json.loads(line[len("data: "):]))
    return out


def last_row(client) -> dict:
    return client.get("/gateway/metrics").json()["requests"][0]


# =============================================================================
# Anthropic Messages: Claude Code against a local model
# =============================================================================


def test_claude_code_request_non_streaming(client, mock_model):
    instance_id = serve_model(client)
    mock_model.queue_reply(
        reasoning="The file was read; summarize it.",
        content="README.md describes Manifold.",
        usage={"prompt_tokens": 1200, "completion_tokens": 30,
               "total_tokens": 1230,
               "prompt_tokens_details": {"cached_tokens": 1000}})
    resp = client.post("/v1/messages?beta=true",
                       json=claude_code_request(stream=False),
                       headers={"x-api-key": "anything",
                                "anthropic-version": "2023-06-01"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["type"] == "message" and body["role"] == "assistant"
    assert body["id"].startswith("msg_")
    assert body["model"] == "claude-sonnet-4-5"       # what the client asked
    assert body["content"] == [
        {"type": "thinking", "thinking": "The file was read; summarize it.",
         "signature": ""},
        {"type": "text", "text": "README.md describes Manifold."}]
    assert body["stop_reason"] == "end_turn"
    assert body["usage"] == {
        "input_tokens": 200, "output_tokens": 30,
        "cache_read_input_tokens": 1000, "cache_creation_input_tokens": None}
    assert resp.headers["request-id"].startswith("req_")

    # What the model server was actually sent: an OpenAI chat request for
    # the model that IS served (single-model fleet answers to any name).
    sent = mock_model.tool_requests[-1]["payload"]
    assert sent["model"] == MODEL
    assert [m["role"] for m in sent["messages"]] == [
        "system", "user", "assistant", "tool", "user"]
    assert sent["messages"][2]["tool_calls"][0]["id"] == "toolu_01"
    assert sent["messages"][3] == {"role": "tool", "tool_call_id": "toolu_01",
                                   "content": "# Manifold"}
    assert [t["function"]["name"] for t in sent["tools"]] == ["Read", "Bash"]
    assert sent["max_tokens"] == 4096 and "stream" not in sent

    row = last_row(client)
    assert row["protocol"] == "anthropic_messages"
    assert (row["requested_model"], row["resolved_model"]) == (
        "claude-sonnet-4-5", MODEL)
    assert row["instance_id"] == instance_id and row["status_code"] == 200
    assert (row["prompt_tokens"], row["cached_tokens"],
            row["completion_tokens"]) == (1200, 1000, 30)
    assert row["tool_calls_count"] == 0 and row["tool_repairs_count"] == 0
    assert row["ttft_ms"] is None and row["tokens_per_sec"] is None


def test_claude_code_request_streaming_with_parallel_tool_use(client,
                                                              mock_model):
    serve_model(client)
    mock_model.queue_reply(
        reasoning="Two files to read.", content="Reading both.",
        tool_calls=[
            {"id": "call_a", "name": "Read",
             "arguments": {"file_path": "a.py"}},
            {"id": "call_b", "name": "Bash",
             "arguments": '{"command": "ls",}'}],     # trailing comma
        usage={"prompt_tokens": 500, "completion_tokens": 40,
               "total_tokens": 540})
    with client.stream("POST", "/v1/messages", json=claude_code_request(),
                       headers={"x-api-key": "k"}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        text = "".join(resp.iter_text())
    events = parse_anthropic(sse(text))
    names = [name for name, _ in events]
    assert names[0] == "message_start" and names[-2:] == [
        "message_delta", "message_stop"]
    assert "data: [DONE]" not in text                  # not Anthropic's
    message = accumulate(events)
    assert message["content"] == [
        {"type": "thinking", "thinking": "Two files to read.",
         "signature": ""},
        {"type": "text", "text": "Reading both."},
        {"type": "tool_use", "id": "call_a", "name": "Read",
         "input": {"file_path": "a.py"}},
        {"type": "tool_use", "id": "call_b", "name": "Bash",
         "input": {"command": "ls"}}]                  # repaired
    assert message["stop_reason"] == "tool_use"
    assert message["usage"]["input_tokens"] == 500
    assert message["usage"]["output_tokens"] == 40
    assert message["model"] == "claude-sonnet-4-5"

    # The upstream was asked for usage even though Anthropic clients have
    # no such option.
    sent = mock_model.tool_requests[-1]["payload"]
    assert sent["stream_options"] == {"include_usage": True}

    row = last_row(client)
    assert row["stream"] is True and row["status_code"] == 200
    assert row["tool_calls_count"] == 2 and row["tool_repairs_count"] == 1
    assert isinstance(row["ttft_ms"], int)
    assert row["completion_tokens"] == 40


def test_the_tool_result_round_trip_then_a_final_answer(client, mock_model):
    """Turn 1 returns tool_use; the client runs the tools and sends
    tool_result blocks; turn 2 answers."""
    serve_model(client)
    mock_model.queue_reply(tool_calls=[
        {"id": "call_1", "name": "Read", "arguments": {"file_path": "x"}},
        {"id": "call_2", "name": "Read", "arguments": {"file_path": "y"}}])
    first = client.post("/v1/messages", json={
        "model": "claude-sonnet-4-5", "max_tokens": 256,
        "tools": claude_code_request()["tools"],
        "messages": [{"role": "user", "content": "compare x and y"}]}).json()
    assert first["stop_reason"] == "tool_use"
    uses = [b for b in first["content"] if b["type"] == "tool_use"]
    assert [u["id"] for u in uses] == ["call_1", "call_2"]

    mock_model.queue_reply(content="They are the same.")
    second = client.post("/v1/messages", json={
        "model": "claude-sonnet-4-5", "max_tokens": 256,
        "tools": claude_code_request()["tools"],
        "messages": [
            {"role": "user", "content": "compare x and y"},
            {"role": "assistant", "content": first["content"]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1",
                 "content": "alpha"},
                {"type": "tool_result", "tool_use_id": "call_2",
                 "content": [{"type": "text", "text": "alpha"}]}]}]}).json()
    assert second["content"] == [{"type": "text",
                                  "text": "They are the same."}]
    assert second["stop_reason"] == "end_turn"
    sent = mock_model.tool_requests[-1]["payload"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool"]
    assert [c["id"] for c in sent[1]["tool_calls"]] == ["call_1", "call_2"]
    assert [m["content"] for m in sent[2:]] == ["alpha", "alpha"]


def test_count_tokens_uses_the_tokenizer_or_says_it_estimated(client,
                                                              mock_model):
    body = claude_code_request()
    body.pop("max_tokens")
    # Nothing served: still an answer, and it says what kind.
    resp = client.post("/v1/messages/count_tokens", json=body)
    assert resp.status_code == 200
    assert resp.headers["x-manifold-token-count"] == "estimate"
    estimate = resp.json()["input_tokens"]
    assert isinstance(estimate, int) and estimate > 0
    assert client.post("/v1/messages/count_tokens",
                       json=body).json()["input_tokens"] == estimate

    serve_model(client)
    resp = client.post("/v1/messages/count_tokens?beta=true", json=body)
    assert resp.status_code == 200
    assert resp.headers["x-manifold-token-count"] == "tokenizer"
    assert resp.json() == {
        "input_tokens": mock_model.tokenize_requests[-1] and resp.json()[
            "input_tokens"]}
    assert mock_model.tokenize_requests[-1]["payload"]["model"] == MODEL

    mock_model.tokenize_supported = False
    resp = client.post("/v1/messages/count_tokens", json=body)
    assert resp.headers["x-manifold-token-count"] == "estimate"
    assert resp.json()["input_tokens"] == estimate


def test_anthropic_errors_use_anthropics_envelope(client, mock_model):
    # Nothing served, and no machine: a 400, whose text Claude Code shows.
    resp = client.post("/v1/messages", json=claude_code_request(stream=False))
    assert resp.status_code == 400
    body = resp.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["message"].startswith("No model is being served")
    # A machine is there that may serve one in a moment.
    client.app.state.orchestrator.db.a_machine_is_on = lambda: True
    later = client.post("/v1/messages", json=claude_code_request(stream=False))
    assert (later.status_code, later.json()["error"]["type"]) == (503, "overloaded_error")
    assert body["request_id"] == resp.headers["request-id"]
    # A request the translator refuses.
    bad = claude_code_request(stream=False)
    bad.pop("max_tokens")
    resp = client.post("/v1/messages", json=bad)
    assert resp.status_code == 400
    assert resp.json()["error"] == {"type": "invalid_request_error",
                                    "message": "max_tokens: Field required"}
    assert client.post("/v1/messages", content=b"{nope").status_code == 400

    serve_model(client)
    # The model server says the prompt does not fit: Claude Code needs to
    # read "prompt is too long" to compact and continue.
    overflow = json.dumps({"error": {"message": (
        "This model's maximum context length is 8192 tokens. However, you "
        "requested 10000 tokens (9000 in the messages, 1000 in the "
        "completion). Please reduce the length of the messages."),
        "type": "BadRequestError", "code": 400}})
    for stream in (False, True):
        mock_model.queue_error(f"model returned 400: {overflow}", status=400,
                               body=overflow)
        resp = client.post("/v1/messages",
                           json=claude_code_request(stream=stream))
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"] == {
            "type": "invalid_request_error",
            "message": "prompt is too long: 9000 tokens > 8192 maximum"}
    assert last_row(client)["status_code"] == 400

    # A prompt that FITS, refused only because of the client's max_tokens
    # ceiling (Claude Code asks for 32,000), is retried with what fits.
    fits = json.dumps({"error": {"message": (
        "This model's maximum context length is 8192 tokens. However, you "
        "requested 12096 tokens (8000 in the messages, 4096 in the "
        "completion).")}})
    mock_model.queue_error(f"model returned 400: {fits}", status=400,
                           body=fits)
    mock_model.queue_reply(content="ok")
    resp = client.post("/v1/messages", json=claude_code_request(stream=False))
    assert resp.status_code == 200, resp.text
    assert mock_model.tool_requests[-1]["payload"]["max_tokens"] == 176

    # A tool call whose arguments cannot be made into an object is an
    # error, never an empty input the client would run a tool with.
    mock_model.queue_reply(tool_calls=[
        {"name": "Bash", "arguments": '{"command": "rm -rf'}])
    resp = client.post("/v1/messages", json=claude_code_request(stream=False))
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "api_error"
    assert "Bash" in resp.json()["error"]["message"]


def test_a_failure_after_the_stream_started_is_an_error_event(client,
                                                              mock_model):
    serve_model(client)
    mock_model.queue_reply(content="partial", tool_calls=[
        {"name": "Bash", "arguments": '{"command": "ls'}])
    with client.stream("POST", "/v1/messages",
                       json=claude_code_request()) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    events = parse_anthropic(sse(text))
    assert events[-1][0] == "error"
    assert not any(name == "message_stop" for name, _ in events)


# =============================================================================
# OpenAI Responses: Codex CLI and the Agents SDK
# =============================================================================


def test_codex_request_streaming(client, mock_model):
    instance_id = serve_model(client)
    mock_model.queue_reply(
        reasoning="List first.", content="Listing the files.",
        tool_calls=[{"id": "call_9", "name": "shell",
                     "arguments": {"command": ["ls", "-la"]}}],
        usage={"prompt_tokens": 800, "completion_tokens": 25,
               "total_tokens": 825,
               "prompt_tokens_details": {"cached_tokens": 600}})
    with client.stream("POST", "/v1/responses", json=codex_request(),
                       headers={"Authorization": "Bearer k",
                                "Accept": "text/event-stream"}) as resp:
        assert resp.status_code == 200
        assert resp.headers["x-manifold-dropped-tools"] == "web_search"
        text = "".join(resp.iter_text())
    events = data_events(text)
    types = [e["type"] for e in events]
    assert types[0] == "response.created"
    assert types[-1] == "response.completed"
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    response_id = events[0]["response"]["id"]
    assert response_id.startswith("resp_")
    # The same response id on every lifecycle event (the SDK checks).
    assert all(e["response"]["id"] == response_id for e in events
               if "response" in e)
    # Codex acts on output_item.done: each one is a complete item.
    done = [e["item"] for e in events
            if e["type"] == "response.output_item.done"]
    assert [item["type"] for item in done] == [
        "reasoning", "message", "function_call"]
    assert done[1]["content"][0]["text"] == "Listing the files."
    assert done[2] == {
        "type": "function_call", "id": done[2]["id"], "call_id": "call_9",
        "name": "shell", "arguments": '{"command": ["ls", "-la"]}',
        "status": "completed"}
    final = events[-1]["response"]
    assert final["status"] == "completed" and final["output"] == done
    assert final["usage"] == {
        "input_tokens": 800, "input_tokens_details": {"cached_tokens": 600},
        "output_tokens": 25, "total_tokens": 825}
    assert final["store"] is False                    # Codex sends store:false
    assert final["model"] == "gpt-5-codex"

    sent = mock_model.tool_requests[-1]["payload"]
    assert sent["model"] == MODEL
    assert [m["role"] for m in sent["messages"]] == [
        "system", "user", "assistant", "tool"]
    assert [t["function"]["name"] for t in sent["tools"]] == ["shell"]
    row = last_row(client)
    assert row["protocol"] == "openai_responses"
    assert row["instance_id"] == instance_id
    assert (row["prompt_tokens"], row["cached_tokens"]) == (800, 600)
    assert row["tool_calls_count"] == 1


def test_responses_non_streaming_and_previous_response_id(client, mock_model):
    serve_model(client)
    mock_model.queue_reply(content="Paris.")
    first = client.post("/v1/responses", json={
        "model": "gpt-5", "instructions": "Answer in one word.",
        "input": "Capital of France?"})
    assert first.status_code == 200, first.text
    one = first.json()
    assert one["object"] == "response" and one["status"] == "completed"
    assert one["store"] is True
    assert one["output"][0]["content"][0]["text"] == "Paris."
    assert one["usage"]["input_tokens"] > 0           # counted, not zero

    mock_model.queue_reply(content="Berlin.")
    two = client.post("/v1/responses", json={
        "model": "gpt-5", "instructions": "Still one word.",
        "input": "And Germany?", "previous_response_id": one["id"]}).json()
    assert two["previous_response_id"] == one["id"]
    assert two["output"][0]["content"][0]["text"] == "Berlin."
    # The stored conversation came back; the OLD instructions did not.
    assert mock_model.requests[-1]["payload"]["messages"] == [
        {"role": "system", "content": "Still one word."},
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And Germany?"}]

    # A chain three long.
    mock_model.queue_reply(content="Rome.")
    three = client.post("/v1/responses", json={
        "model": "gpt-5", "input": "Italy?",
        "previous_response_id": two["id"]}).json()
    assert three["status"] == "completed"
    assert len(mock_model.requests[-1]["payload"]["messages"]) == 5


def test_a_later_system_message_reaches_the_model_in_the_users_turn(client, mock_model):
    """Claude Code and Codex say things as the system while a conversation goes on.
    Qwen3.6 refuses such a request, gpt-oss leaves the message out (Phase 387)."""
    serve_model(client)
    note = "<system_message>\nBe quick.\n</system_message>"
    expected = [{"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
                {"role": "user", "content": f"{note}\n\nGo on."}]
    later = [{"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hi."},
             {"role": "system", "content": "Be quick."},
             {"role": "user", "content": "Go on."}]
    for path, body in (
            ("/v1/chat/completions", {"messages": [expected[0], *later]}),
            ("/v1/messages", {"system": "You are an agent.", "messages": later,
                              "max_tokens": 50}),
            ("/v1/responses", {"instructions": "You are an agent.", "input": later})):
        for stream in (False, True):
            mock_model.queue_reply(content="Done.")
            answer = client.post(path, json={"model": MODEL, "stream": stream, **body})
            assert answer.status_code == 200, answer.text
            assert mock_model.requests[-1]["payload"]["messages"] == expected, path

    # Who wants the request as it is says so.
    client.post("/v1/chat/completions", headers={"X-Manifold-Raw": "1"},
                json={"model": MODEL, "messages": later})
    assert mock_model.requests[-1]["payload"]["messages"] == later


def test_a_streamed_response_can_be_continued(client, mock_model):
    serve_model(client)
    mock_model.queue_reply(content="Sure.", tool_calls=[
        {"id": "call_1", "name": "shell", "arguments": {"command": ["pwd"]}}])
    body = codex_request(store=True, input="where am I?")
    with client.stream("POST", "/v1/responses", json=body) as resp:
        events = data_events("".join(resp.iter_text()))
    response_id = events[-1]["response"]["id"]
    assert events[-1]["response"]["store"] is True
    mock_model.queue_reply(content="In /repo.")
    follow = client.post("/v1/responses", json={
        "model": "gpt-5-codex", "previous_response_id": response_id,
        "tools": codex_request()["tools"],
        "input": [{"type": "function_call_output", "call_id": "call_1",
                   "output": "/repo"}]})
    assert follow.status_code == 200, follow.text
    sent = mock_model.tool_requests[-1]["payload"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"][0]["id"] == "call_1"
    assert sent[2] == {"role": "tool", "tool_call_id": "call_1",
                       "content": "/repo"}


def test_store_false_and_unknown_previous_response(client, mock_model):
    serve_model(client)
    mock_model.queue_reply(content="ok")
    kept_out = client.post("/v1/responses", json={
        "model": "gpt-5", "input": "hi", "store": False}).json()
    assert kept_out["store"] is False
    for previous in (kept_out["id"], "resp_does_not_exist"):
        resp = client.post("/v1/responses", json={
            "model": "gpt-5", "input": "again",
            "previous_response_id": previous})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "previous_response_not_found"
    resp = client.post("/v1/responses", json={"model": "gpt-5"})
    assert resp.status_code == 400
    assert "input" in resp.json()["error"]["message"]


def test_responses_stream_failure_is_response_failed(client, mock_model):
    serve_model(client)
    # Nothing answered in time to be an HTTP error is covered by the pure
    # tests; here the upstream refuses outright, before streaming.
    overflow = json.dumps({"error": {"message": (
        "This model's maximum context length is 8192 tokens. However, you "
        "requested 9000 tokens.")}})
    mock_model.queue_error(f"model returned 400: {overflow}", status=400,
                           body=overflow)
    resp = client.post("/v1/responses", json=codex_request())
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "context_length_exceeded"


# =============================================================================
# OpenAI Chat: the reliability middleware
# =============================================================================


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"]}}}]


def chat(client, **body):
    return client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "weather?"}],
        **body})


def test_inline_think_becomes_reasoning_content(client, mock_model):
    serve_model(client)
    mock_model.queue_reply(content="<think>Simple sum.</think>\n\n4")
    body = chat(client).json()
    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == "Simple sum."
    assert message["content"] == "4"

    mock_model.queue_reply(content="<think>Simple sum.</think>\n\n4")
    with client.stream("POST", "/v1/chat/completions", json={
            "model": MODEL, "stream": True,
            "messages": [{"role": "user", "content": "2+2"}]}) as resp:
        chunks = data_events("".join(resp.iter_text()))
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == \
        "Simple sum."
    assert "".join(d.get("content", "") for d in deltas) == "4"
    assert not any("<think>" in json.dumps(d) for d in deltas)


def test_raw_header_turns_the_middleware_off(client, mock_model):
    serve_model(client)
    text = "<think>Simple sum.</think>\n\n4"
    mock_model.queue_reply(content=text)
    body = client.post("/v1/chat/completions", headers={"X-Manifold-Raw": "1"},
                       json={"model": MODEL, "messages": [
                           {"role": "user", "content": "2+2"}]}).json()
    assert body["choices"][0]["message"]["content"] == text
    assert "reasoning_content" not in body["choices"][0]["message"]

    mock_model.queue_reply(content=text)
    with client.stream("POST", "/v1/chat/completions",
                       headers={"X-Manifold-Raw": "1"},
                       json={"model": MODEL, "stream": True, "messages": [
                           {"role": "user", "content": "2+2"}]}) as resp:
        chunks = data_events("".join(resp.iter_text()))
    assert "".join(c["choices"][0]["delta"].get("content", "")
                   for c in chunks if c["choices"]) == text
    # The usage chunk the GATEWAY asked the server for is not forwarded to
    # a client that did not ask.
    assert all(c["choices"] for c in chunks)
    row = last_row(client)
    assert row["completion_tokens"] is not None      # still measured
    assert row["tool_repairs_count"] is None         # not looked at


def test_a_leaked_tool_call_is_recovered_and_counted(client, mock_model):
    serve_model(client)
    leaked = ('Let me check.\n<tool_call>\n{"name": "get_weather", '
              '"arguments": {"city": "Paris"}}\n</tool_call>')
    mock_model.queue_reply(content=leaked)
    body = chat(client, tools=TOOLS).json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Let me check."
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    row = last_row(client)
    assert (row["tool_calls_count"], row["tool_repairs_count"]) == (1, 1)


def test_repair_never_invents_a_call_or_a_missing_field(client, mock_model):
    serve_model(client)
    cases = [
        # A tool that was not declared.
        '<tool_call>{"name": "delete_everything", "arguments": {}}</tool_call>',
        # A required field is missing: not filled in, not called.
        '<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>',
        # Not JSON at all.
        '<tool_call>get_weather(city=Paris)</tool_call>',
    ]
    for text in cases:
        mock_model.queue_reply(content=text)
        choice = chat(client, tools=TOOLS).json()["choices"][0]
        assert "tool_calls" not in choice["message"], text
        assert choice["message"]["content"] == text
        assert last_row(client)["tool_repairs_count"] == 0
    # Without declared tools the text is just text.
    mock_model.queue_reply(content=cases[1])
    choice = chat(client).json()["choices"][0]
    assert choice["message"]["content"] == cases[1]


def test_malformed_structured_arguments_are_repaired_only_syntactically(
        client, mock_model):
    serve_model(client)
    mock_model.queue_reply(tool_calls=[
        {"name": "get_weather",
         "arguments": '```json\n{"city": "Paris",}\n```'}])
    call = chat(client, tools=TOOLS).json()["choices"][0]["message"][
        "tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert last_row(client)["tool_repairs_count"] == 1
    # Beyond syntax nothing is guessed: the client gets the model's string.
    broken = '{"city": "Par'
    mock_model.queue_reply(tool_calls=[
        {"name": "get_weather", "arguments": broken}])
    call = chat(client, tools=TOOLS).json()["choices"][0]["message"][
        "tool_calls"][0]
    assert call["function"]["arguments"] == broken


def test_stream_usage_is_forwarded_only_when_the_client_asked(client,
                                                              mock_model):
    serve_model(client)

    def run(**extra):
        with client.stream("POST", "/v1/chat/completions", json={
                "model": MODEL, "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
                **extra}) as resp:
            return data_events("".join(resp.iter_text()))

    assert all("usage" not in c for c in run())
    asked = run(stream_options={"include_usage": True})
    assert asked[-1]["choices"] == [] and asked[-1]["usage"][
        "completion_tokens"] > 0
    # Either way the gateway measured it.
    row = last_row(client)
    assert row["completion_tokens"] > 0 and isinstance(row["ttft_ms"], int)


# =============================================================================
# embeddings
# =============================================================================


def test_embeddings(client, mock_model):
    instance_id = serve_model(client)
    resp = client.post("/v1/embeddings", json={
        "model": MODEL, "input": ["hello world", "bye"]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert body["usage"]["prompt_tokens"] == 3
    assert mock_model.embedding_requests[-1]["payload"]["model"] == MODEL
    row = last_row(client)
    assert row["protocol"] == "embeddings" and row["prompt_tokens"] == 3
    assert row["instance_id"] == instance_id
    assert row["completion_tokens"] is None and row["tokens_per_sec"] is None

    assert client.post("/v1/embeddings",
                       json={"model": MODEL}).status_code == 400
    # A server with no embeddings route says so in its own status.
    mock_model.embeddings_supported = False
    resp = client.post("/v1/embeddings", json={"model": MODEL, "input": "x"})
    assert resp.status_code == 404
    assert last_row(client)["status_code"] == 404


# =============================================================================
# multi-LoRA
# =============================================================================


LORA = {"lora_name": "coder", "lora_path": "/data/outputs/coder-v1"}


def test_load_a_lora_then_route_to_it_by_name(client, mock_model):
    instance_id = serve_model(client)
    resp = client.post(f"/instances/{instance_id}/loras/load", json=LORA)
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "instance_id": instance_id, "port": 8080, "lora_name": "coder",
        "engine": "vllm", "action": "load",
        "lora_path": "/data/outputs/coder-v1"}
    assert mock_model.lora_calls[-1] == {
        "action": "load", "port": 8080, "name": "coder",
        "path": "/data/outputs/coder-v1", "engine": "vllm"}

    # Routable at once (the readiness cache was dropped), and listed.
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == [MODEL, "coder"]
    body = client.post("/v1/chat/completions", json={
        "model": "coder",
        "messages": [{"role": "user", "content": "hi"}]}).json()
    assert body["choices"][0]["message"]["content"] == "Mock reply to: hi"
    # THE bug this phase fixes: the adapter's name went upstream, not the
    # base model's.
    assert mock_model.requests[-1]["payload"]["model"] == "coder"
    assert last_row(client)["resolved_model"] == "coder"
    # The base model still answers to its own name.
    client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
    assert mock_model.requests[-1]["payload"]["model"] == MODEL
    # With two names served, an unknown one is no longer guessed at.
    resp = client.post("/v1/chat/completions", json={
        "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"

    audit = [e["action"] for e in client.get("/audit").json()["entries"]]
    assert "lora_load" in audit

    resp = client.post(f"/instances/{instance_id}/loras/unload",
                       json={"lora_name": "coder"})
    assert resp.status_code == 200 and resp.json()["action"] == "unload"
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == [
        MODEL]


def test_the_servers_of_an_instance_and_their_adapters(client, mock_model, monkeypatch):
    """The dashboard's dialog could load an adapter, and showed neither that it
    was there nor a way to take it out."""
    instance_id = serve_model(client)

    def server():
        found = client.get(f"/instances/{instance_id}/endpoints").json()["servers"]
        assert len(found) == 1
        return found[0]

    assert server() == {"port": 8080, "model": MODEL, "ready": True,
                        "loras": [], "takes_loras": False}
    client.post(f"/instances/{instance_id}/loras/load", json=LORA)
    assert server()["loras"] == ["coder"] and server()["model"] == MODEL
    client.post(f"/instances/{instance_id}/loras/unload", json={"lora_name": "coder"})
    assert server()["loras"] == []

    # Not answering is not "no adapters".
    async def silent(port):
        raise ModelClientError("connection refused")

    monkeypatch.setattr(mock_model, "model_info", silent)
    client.app.state.dispatcher._readiness.clear()
    assert server()["ready"] is False and server()["loras"] is None
    # And neither is an instance without a connection.
    assert client.get("/instances/i-nope/endpoints").json() == {
        "endpoints": [], "servers": None}


@pytest.mark.parametrize("body,needle", [
    ({"lora_name": "coder", "lora_path": "/etc/passwd"}, "inside"),
    ({"lora_name": "coder", "lora_path": "/data/outputs/../../root/x"}, ".."),
    ({"lora_name": "coder", "lora_path": "outputs/coder"}, "absolute"),
    ({"lora_name": "coder", "lora_path": "/data/outputs"}, "inside"),
    ({"lora_name": "coder", "lora_path": "/home/ubuntu/coder"}, "inside"),
    ({"lora_name": "bad name", "lora_path": "/data/outputs/x"}, "lora_name"),
    ({"lora_name": "../x", "lora_path": "/data/outputs/x"}, "lora_name"),
    ({"lora_name": "x" * 65, "lora_path": "/data/outputs/x"}, "lora_name"),
])
def test_lora_path_jail_and_name_rule(client, mock_model, body, needle):
    instance_id = serve_model(client)
    resp = client.post(f"/instances/{instance_id}/loras/load", json=body)
    assert resp.status_code == 422, resp.text
    assert needle in resp.json()["detail"]
    assert mock_model.lora_calls == []            # nothing reached the server
    audit = [e["action"] for e in client.get("/audit").json()["entries"]]
    assert "lora_load_refused" in audit


def test_lora_route_refusals(client, mock_model):
    assert client.post("/instances/i-nope/loras/load",
                       json=LORA).status_code == 404
    instance_id = serve_model(client)
    assert client.post(f"/instances/{instance_id}/loras/load",
                       json={"lora_name": "coder"}).status_code == 422
    assert client.post(f"/instances/{instance_id}/loras/load",
                       json={**LORA, "port": 9999}).status_code == 404
    assert client.post(f"/instances/{instance_id}/loras/load",
                       json=LORA).status_code == 200
    again = client.post(f"/instances/{instance_id}/loras/load", json=LORA)
    assert again.status_code == 400
    assert "unload it first" in again.json()["detail"]
    missing = client.post(f"/instances/{instance_id}/loras/unload",
                          json={"lora_name": "never-loaded"})
    assert missing.status_code == 404
    # A server started without runtime LoRA loading has no such route.
    mock_model.lora_supported = False
    resp = client.post(f"/instances/{instance_id}/loras/load",
                       json={"lora_name": "other",
                             "lora_path": "/data/models/other"})
    assert resp.status_code == 409
    assert "enable_lora" in resp.json()["detail"]


# =============================================================================
# aliases
# =============================================================================


def test_aliases_route_and_validate(client, mock_model):
    serve_model(client)
    assert client.get("/gateway/aliases").json() == {
        "aliases": {}, "include_local_engines": False, "answering": []}
    saved = client.put("/gateway/aliases", json={"aliases": {
        "manifold/coder": {"targets": [MODEL]}, "gone": {"targets": ["org/not-served"]}}})
    assert saved.status_code == 200, saved.text
    assert client.get("/gateway/aliases").json()["answering"] == ["manifold/coder"]
    assert saved.json()["aliases"]["manifold/coder"] == {
        "targets": [MODEL], "allow_paid": False}
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == [MODEL, "manifold/coder"]
    client.post("/v1/chat/completions", json={
        "model": "manifold/coder",
        "messages": [{"role": "user", "content": "hi"}]})
    assert mock_model.requests[-1]["payload"]["model"] == MODEL
    row = last_row(client)
    assert (row["requested_model"], row["resolved_model"]) == (
        "manifold/coder", MODEL)
    assert "gateway_aliases" in [
        e["action"] for e in client.get("/audit").json()["entries"]]

    # A paid API target needs the explicit opt-in, at save time.
    refused = client.put("/gateway/aliases", json={"aliases": {
        "best": {"targets": [MODEL, "api:claude"]}}})
    assert refused.status_code == 422
    assert "allow_paid" in refused.json()["detail"]
    assert "best" not in client.get("/gateway/aliases").json()["aliases"]
    # And a paid API can never be asked for directly.
    resp = client.post("/v1/chat/completions", json={
        "model": "api:claude",
        "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "paid_api_not_allowed"


# =============================================================================
# telemetry
# =============================================================================


def test_gateway_metrics_are_truthful(client, mock_model):
    empty = client.get("/gateway/metrics").json()
    assert empty == {"requests": [], "summary": [], "replicas": {}}

    # A request that fails before it is routed: every unknown is null.
    resp = client.post("/v1/chat/completions", json={
        "model": "nope", "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 404
    row = last_row(client)
    assert row["status_code"] == 404 and row["requested_model"] == "nope"
    for key in ("resolved_model", "instance_id", "prompt_tokens",
                "cached_tokens", "completion_tokens", "ttft_ms",
                "tokens_per_sec", "tool_calls_count", "tool_repairs_count"):
        assert row[key] is None, key
    assert isinstance(row["total_ms"], int)
    assert row["error"].startswith("No model is being served")

    serve_model(client)
    # The server reports no usage at all: counts are null, never 0.
    mock_model.queue_reply(content="hi", usage={})
    client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "x"}]})
    row = last_row(client)
    assert row["status_code"] == 200
    assert row["prompt_tokens"] is None and row["completion_tokens"] is None
    assert row["cached_tokens"] is None
    assert row["tool_calls_count"] == 0            # measured: none were made

    # Usage without the cache detail: cached_tokens stays unknown.
    client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "x y"}]})
    row = last_row(client)
    assert row["prompt_tokens"] == 5 and row["cached_tokens"] is None
    assert row["ttft_ms"] is None and row["tokens_per_sec"] is None

    body = client.get("/gateway/metrics",
                      params={"protocol": "openai_chat", "limit": 2}).json()
    assert len(body["requests"]) == 2
    summary = {(s["protocol"], s["resolved_model"]): s
               for s in body["summary"]}
    served = summary[("openai_chat", MODEL)]
    assert served["requests"] == 2 and served["failed"] == 0
    assert served["usage_measured"] == 1 and served["prompt_tokens"] == 5
    assert served["cache_measured"] == 0 and served["cached_tokens"] is None
    assert served["avg_ttft_ms"] is None and served["ttft_measured"] == 0
    assert served["avg_tokens_per_sec"] is None
    unrouted = summary[("openai_chat", None)]
    assert unrouted["requests"] == 1 and unrouted["failed"] == 1
    assert client.get("/gateway/metrics",
                      params={"protocol": "smoke"}).status_code == 422


# =============================================================================
# who may call what
# =============================================================================


OWNER = "owner-token-for-tests"


@pytest.fixture
def team(tmp_path, mock_client, mock_storage, mock_sidecar, mock_model):
    app = create_app(
        make_settings(tmp_path, api_token=OWNER),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env",
    )
    with TestClient(app, headers={"Authorization": f"Bearer {OWNER}"}) as owner:
        def mint(name, role):
            token = owner.post("/principals", json={
                "name": name, "role": role}).json()["token"]
            return token
        yield owner, mint("watcher", "viewer"), mint("worker", "operator")


def test_gateway_roles(team):
    owner, viewer_token, operator_token = team
    instance_id = serve_model(owner)
    anonymous = TestClient(owner.app)
    viewer = {"Authorization": f"Bearer {viewer_token}"}
    operator = {"Authorization": f"Bearer {operator_token}"}
    message = {"model": MODEL, "max_tokens": 16,
               "messages": [{"role": "user", "content": "hi"}]}

    # No credential: each protocol's own 401 envelope.
    resp = anonymous.post("/v1/messages", json=message)
    assert resp.status_code == 401
    assert resp.json()["error"]["type"] == "authentication_error"
    assert resp.json()["type"] == "error"
    resp = anonymous.post("/v1/responses", json={"model": MODEL, "input": "x"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "invalid_api_key"
    assert anonymous.post("/v1/embeddings", json={
        "model": MODEL, "input": "x"}).status_code == 401
    assert anonymous.post("/v1/messages/count_tokens",
                          json=message).status_code == 401
    assert anonymous.get("/gateway/metrics").status_code == 401

    # Both header styles carry the same credential.
    for headers in (operator, {"x-api-key": operator_token}):
        for path, body in (("/v1/messages", message),
                           ("/v1/responses", {"model": MODEL, "input": "x"}),
                           ("/v1/embeddings", {"model": MODEL, "input": "x"}),
                           ("/v1/chat/completions", {
                               "model": MODEL, "messages": message["messages"]})):
            resp = anonymous.post(path, json=body, headers=headers)
            assert resp.status_code == 200, (path, resp.text)
    assert anonymous.post("/v1/messages", json=message,
                          headers={"x-api-key": "wrong"}).status_code == 401

    # A viewer may count and look, not generate or change anything.
    for headers in (viewer, {"x-api-key": viewer_token}):
        assert anonymous.post("/v1/messages/count_tokens", json=message,
                              headers=headers).status_code == 200
        assert anonymous.get("/v1/models", headers=headers).status_code == 200
        resp = anonymous.post("/v1/messages", json=message, headers=headers)
        assert resp.status_code == 403
        assert resp.json()["error"]["type"] == "permission_error"
        assert anonymous.post("/v1/responses", headers=headers, json={
            "model": MODEL, "input": "x"}).status_code == 403
        assert anonymous.post("/v1/embeddings", headers=headers, json={
            "model": MODEL, "input": "x"}).status_code == 403
    assert anonymous.get("/gateway/metrics", headers=viewer).status_code == 200
    assert anonymous.get("/gateway/aliases", headers=viewer).status_code == 200
    assert anonymous.post(f"/instances/{instance_id}/loras/load", json=LORA,
                          headers=viewer).status_code == 403
    assert anonymous.post(f"/instances/{instance_id}/loras/unload",
                          json={"lora_name": "coder"},
                          headers=viewer).status_code == 403

    # An operator works; only an admin changes where requests may go.
    assert anonymous.post(f"/instances/{instance_id}/loras/load", json=LORA,
                          headers=operator).status_code == 200
    assert anonymous.put("/gateway/aliases", json={"aliases": {}},
                         headers=operator).status_code == 403
    assert owner.put("/gateway/aliases",
                     json={"aliases": {}}).status_code == 200

    # Requests are attributed to who made them.
    principals = {r["principal"]
                  for r in owner.get("/gateway/metrics").json()["requests"]}
    assert principals == {"worker"}


def test_a_stored_response_belongs_to_its_principal(team, mock_model):
    owner, _, operator_token = team
    serve_model(owner)
    anonymous = TestClient(owner.app)
    operator = {"Authorization": f"Bearer {operator_token}"}
    mock_model.queue_reply(content="secret plan")
    mine = owner.post("/v1/responses", json={"model": MODEL,
                                             "input": "plan?"}).json()
    resp = anonymous.post("/v1/responses", headers=operator, json={
        "model": MODEL, "input": "continue",
        "previous_response_id": mine["id"]})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "previous_response_not_found"
    assert owner.post("/v1/responses", json={
        "model": MODEL, "input": "continue",
        "previous_response_id": mine["id"]}).status_code == 200


def test_the_proxy_key_works_in_either_header(tmp_path, mock_client,
                                              mock_storage, mock_sidecar,
                                              mock_model):
    app = create_app(
        make_settings(tmp_path, proxy_api_key="s3cret-token"),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
    )
    message = {"model": MODEL, "max_tokens": 16,
               "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as client:
        serve_model(client)
        assert client.post("/v1/messages", json=message).status_code == 401
        for headers in ({"x-api-key": "s3cret-token"},
                        {"Authorization": "Bearer s3cret-token"}):
            assert client.post("/v1/messages", json=message,
                               headers=headers).status_code == 200
        assert last_row(client)["principal"] == "proxy_key"


# =============================================================================
# Phase 116 review fixes
# =============================================================================


def fast_ping_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                  mock_model, ping_seconds):
    from app.config import GatewaySettings
    return create_app(
        make_settings(tmp_path,
                      gateway=GatewaySettings(ping_seconds=ping_seconds)),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
    )


QUOTED_CALL = ('To run a command I would emit something like this:\n\n```\n'
               '<tool_call>{"name": "Bash", "arguments": {"command": '
               '"rm -rf ~/project"}}</tool_call>\n```\n\n'
               'But I will NOT run that; do you want me to?')


def test_a_quoted_tool_call_is_not_executed_on_any_protocol(client,
                                                            mock_model):
    """The model was TALKING about a tool call (a code block, with prose
    after it). No protocol may turn that into a call."""
    serve_model(client)
    mock_model.queue_reply(content=QUOTED_CALL)
    message = client.post("/v1/messages",
                          json=claude_code_request(stream=False)).json()
    assert message["stop_reason"] == "end_turn"
    assert [b["type"] for b in message["content"]] == ["text"]
    assert message["content"][0]["text"] == QUOTED_CALL

    mock_model.queue_reply(content=QUOTED_CALL)
    with client.stream("POST", "/v1/messages",
                       json=claude_code_request()) as resp:
        streamed = accumulate(parse_anthropic(sse("".join(resp.iter_text()))))
    assert [b["type"] for b in streamed["content"]] == ["text"]
    assert streamed["stop_reason"] == "end_turn"

    bash = [{"type": "function", "function": {
        "name": "Bash", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}},
            "required": ["command"]}}}]
    mock_model.queue_reply(content=QUOTED_CALL)
    choice = chat(client, tools=bash).json()["choices"][0]
    assert "tool_calls" not in choice["message"]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == QUOTED_CALL
    assert last_row(client)["tool_repairs_count"] == 0


def dying_stream(mock_model, exc):
    """Make the mock's next stream deliver one chunk and then fail."""
    async def stream(port, payload):
        mock_model._record(port, payload)
        yield ('data: ' + json.dumps({
            "id": "c", "model": "m", "choices": [{
                "index": 0, "delta": {"content": "Half an ans"},
                "finish_reason": None}]}) + "\n\n")
        raise exc
    mock_model.chat_stream = stream


def test_an_upstream_failure_mid_stream_is_reported_in_every_protocol(
        client, mock_model):
    """The model server dies after the reply started. Each client must be
    TOLD (its SDK would otherwise accept half an answer as complete), and
    the log must not blame the client."""
    serve_model(client)
    failure = ModelClientError("chat stream failed: ReadError: connection "
                               "reset")

    dying_stream(mock_model, failure)
    with client.stream("POST", "/v1/chat/completions", json={
            "model": MODEL, "stream": True,
            "messages": [{"role": "user", "content": "x"}]}) as resp:
        chunks = data_events("".join(resp.iter_text()))
    assert "connection reset" in chunks[-1]["error"]["message"]
    row = last_row(client)
    assert "connection reset" in row["error"]
    assert row["error"] != "client disconnected"

    dying_stream(mock_model, failure)
    with client.stream("POST", "/v1/messages",
                       json=claude_code_request()) as resp:
        events = parse_anthropic(sse("".join(resp.iter_text())))
    assert events[-1][0] == "error"
    assert "connection reset" in events[-1][1]["error"]["message"]
    assert not any(name == "message_stop" for name, _ in events)
    assert "connection reset" in last_row(client)["error"]

    dying_stream(mock_model, failure)
    with client.stream("POST", "/v1/responses",
                       json=codex_request()) as resp:
        events = data_events("".join(resp.iter_text()))
    assert events[-1]["type"] == "response.failed"
    assert "connection reset" in events[-1]["response"]["error"]["message"]
    assert "connection reset" in last_row(client)["error"]


def test_an_error_the_server_reports_inside_its_stream_is_logged(client,
                                                                 mock_model):
    serve_model(client)

    async def stream(port, payload):
        mock_model._record(port, payload)
        yield ('data: {"choices": [{"index": 0, "delta": {"content": "Hal"},'
               ' "finish_reason": null}]}\n\n')
        yield 'data: {"error": {"message": "CUDA out of memory"}}\n\n'
        yield "data: [DONE]\n\n"

    mock_model.chat_stream = stream
    with client.stream("POST", "/v1/chat/completions", json={
            "model": MODEL, "stream": True,
            "messages": [{"role": "user", "content": "x"}]}) as resp:
        text = "".join(resp.iter_text())
    assert "CUDA out of memory" in text         # the client is told
    row = last_row(client)
    # The log records THAT it failed and how, not the server's own words
    # (those can quote the request back).
    assert row["error_code"] == "upstream_stream_error"
    assert "CUDA" not in row["error"] and "not kept here" in row["error"]
    summary = client.get("/gateway/metrics").json()["summary"][0]
    assert summary["failed"] == 1

    # The Anthropic encoder refusing an unparseable call is a failure too.
    del mock_model.chat_stream
    mock_model.queue_reply(tool_calls=[
        {"name": "Bash", "arguments": '{"command": "ls" oops'}])
    with client.stream("POST", "/v1/messages",
                       json=claude_code_request()) as resp:
        "".join(resp.iter_text())
    row = last_row(client)
    assert row["error_code"] == "unusable_model_output"
    assert "Bash" in row["error"]


def test_the_client_hears_from_the_gateway_while_a_tool_call_is_written(
        tmp_path, mock_client, mock_storage, mock_sidecar, mock_model,
        monkeypatch):
    """A long tool call streams steadily to the gateway, which holds it
    until it is whole. The client must not be left in silence meanwhile."""
    import asyncio
    import app.gateway_api as gateway_api
    monkeypatch.setattr(gateway_api, "MIN_KEEPALIVE_SECONDS", 0.01)
    app = fast_ping_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                        mock_model, ping_seconds=0.02)

    async def slow_tool_call(port, payload):
        mock_model._record(port, payload)

        def chunk(delta, finish=None):
            return "data: " + json.dumps({
                "id": "c", "model": "m", "choices": [{
                    "index": 0, "delta": delta,
                    "finish_reason": finish}]}) + "\n\n"

        yield chunk({"tool_calls": [{"index": 0, "id": "call_1",
                                     "type": "function", "function": {
                                         "name": "Bash", "arguments": ""}}]})
        text = json.dumps({"command": "x" * 40})
        for i in range(0, len(text), 8):
            await asyncio.sleep(0.01)          # never silent upstream
            yield chunk({"tool_calls": [{"index": 0, "function": {
                "arguments": text[i:i + 8]}}]})
        yield chunk({}, "tool_calls")
        yield "data: [DONE]\n\n"

    with TestClient(app) as client:
        serve_model(client)
        mock_model.chat_stream = slow_tool_call
        with client.stream("POST", "/v1/messages",
                           json=claude_code_request()) as resp:
            anthropic = "".join(resp.iter_text())
        with client.stream("POST", "/v1/responses",
                           json=codex_request()) as resp:
            responses = "".join(resp.iter_text())
    assert anthropic.count("event: ping") >= 2
    message = accumulate(parse_anthropic(
        [e for e in sse(anthropic) if not e.startswith("event: ping")]))
    assert message["content"][-1]["input"] == {"command": "x" * 40}
    assert responses.count(": keep-alive") >= 2
    assert data_events(responses)[-1]["type"] == "response.completed"


def test_a_tool_call_cut_off_by_the_token_limit_is_not_handed_out(
        client, mock_model):
    serve_model(client)
    cut = dict(content="Writing the file.", finish_reason="length",
               tool_calls=[{"id": "call_1", "name": "Bash",
                            "arguments": '{"command": "echo hel'}])
    mock_model.queue_reply(**cut)
    message = client.post("/v1/messages",
                          json=claude_code_request(stream=False)).json()
    assert message["stop_reason"] == "max_tokens"
    assert [b["type"] for b in message["content"]] == ["text"]

    mock_model.queue_reply(**cut)
    with client.stream("POST", "/v1/responses",
                       json=codex_request()) as resp:
        events = data_events("".join(resp.iter_text()))
    assert events[-1]["type"] == "response.incomplete"
    assert not any(e.get("item", {}).get("type") == "function_call"
                   for e in events)
    # The name arrived and nothing else: not {} for a tool that needs args.
    mock_model.queue_reply(finish_reason="length", tool_calls=[
        {"id": "call_1", "name": "Bash", "arguments": ""}])
    message = client.post("/v1/messages",
                          json=claude_code_request(stream=False)).json()
    assert message["content"] == [] and message["stop_reason"] == "max_tokens"


def test_codex_namespace_tools_reach_the_model_and_come_back_namespaced(
        client, mock_model):
    serve_model(client)
    namespace = {"type": "namespace", "name": "mcp__github",
                 "description": "Tools in the mcp__github namespace.",
                 "tools": [{"type": "function",
                            "name": "mcp__github__list_issues",
                            "parameters": {"type": "object", "properties": {
                                "repo": {"type": "string"}}}}]}
    mock_model.queue_reply(tool_calls=[
        {"id": "call_1", "name": "mcp__github__list_issues",
         "arguments": {"repo": "a/b"}}])
    with client.stream("POST", "/v1/responses", json=codex_request(
            tools=[namespace, {"type": "web_search"}])) as resp:
        assert resp.headers["x-manifold-dropped-tools"] == "web_search"
        events = data_events("".join(resp.iter_text()))
    offered = mock_model.tool_requests[-1]["payload"]["tools"]
    assert [t["function"]["name"] for t in offered] == [
        "mcp__github__list_issues"]
    done = [e["item"] for e in events
            if e["type"] == "response.output_item.done"]
    assert done[0]["namespace"] == "mcp__github"
    assert done[0]["name"] == "mcp__github__list_issues"


def test_bad_request_shapes_are_400s_not_500s(client, mock_model):
    serve_model(client)
    ok = [{"role": "user", "content": "x"}]
    for body in ({"model": MODEL, "messages": 5},
                 {"model": MODEL, "messages": "hi"},
                 {"model": MODEL, "messages": ok, "tools": 5},
                 {"model": MODEL, "messages": ok, "stream": True,
                  "stream_options": "x"},
                 {"model": MODEL, "messages": ok, "stream": True,
                  "stream_options": [["a", 1]]}):
        resp = client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 400, (body, resp.text)
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert last_row(client)["status_code"] == 400
    assert client.post("/v1/chat/completions",
                       content=b"[1, 2]").status_code == 400


def test_an_odd_tool_name_cannot_break_the_response_it_rides_on(client,
                                                                mock_model):
    serve_model(client)
    body = claude_code_request(stream=False)
    body["tools"] = body["tools"] + [
        {"type": "\u65e5\u672c_20250101", "name": "x"},
        {"type": "web_search_20250305", "name": "web_search"},
        {"type": "bad\r\nheader: 1", "name": "y"}]
    resp = client.post("/v1/messages", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-manifold-dropped-tools"] == \
        "unnamed,web_search_20250305,unnamed"
    with client.stream("POST", "/v1/messages",
                       json={**body, "stream": True}) as resp:
        assert resp.status_code == 200
        "".join(resp.iter_text())
    with client.stream("POST", "/v1/responses", json=codex_request(
            tools=[{"type": "\u65e5\u672c"}])) as resp:
        assert resp.status_code == 200
        assert resp.headers["x-manifold-dropped-tools"] == "unnamed"
        "".join(resp.iter_text())


def test_a_gateway_bug_is_a_500_in_the_protocols_envelope_with_a_log_row(
        client, mock_model, monkeypatch):
    serve_model(client)

    async def boom(*args, **kwargs):
        raise KeyError("a bug")

    monkeypatch.setattr(client.app.state.gateway, "plan", boom)
    resp = client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 500
    error = resp.json()["error"]
    assert error["code"] == "internal_error" and "a bug" not in error["message"]
    assert resp.headers["x-request-id"] in error["message"]
    row = last_row(client)
    assert (row["status_code"], row["error"]) == (
        500, "internal error: KeyError")
    resp = client.post("/v1/messages", json=claude_code_request(stream=False))
    assert resp.status_code == 500
    assert resp.json()["type"] == "error"
    assert resp.json()["error"]["type"] == "api_error"
    resp = client.post("/v1/responses", json=codex_request(stream=False))
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "internal_error"


def test_metrics_filters_cover_both_halves_and_since_is_a_real_time(
        client, mock_model):
    serve_model(client)
    client.post("/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": "x"}]})
    client.post("/v1/embeddings", json={"model": MODEL, "input": "x"})
    only = client.get("/gateway/metrics",
                      params={"protocol": "embeddings"}).json()
    assert {r["protocol"] for r in only["requests"]} == {"embeddings"}
    assert {s["protocol"] for s in only["summary"]} == {"embeddings"}
    # Any offset is understood; the comparison is in UTC.
    past = client.get("/gateway/metrics",
                      params={"since": "2020-01-01T00:00:00-08:00"}).json()
    assert len(past["requests"]) == 2 and len(past["summary"]) == 2
    future = client.get("/gateway/metrics",
                        params={"since": "2999-01-01T00:00:00Z"}).json()
    assert future["requests"] == [] and future["summary"] == []
    assert client.get("/gateway/metrics",
                      params={"since": "yesterday"}).status_code == 422


def test_an_unusable_stored_alias_is_shown_and_refused(client, mock_model):
    serve_model(client)
    client.app.state.gateway._db.set_preferences("gateway", {"aliases": {
        "manifold/smart": {"targets": ["api:gone"], "allow_paid": True},
        "manifold/ok": {"targets": [MODEL], "allow_paid": False}}})
    shown = client.get("/gateway/aliases").json()
    assert list(shown["aliases"]) == ["manifold/ok"]
    assert "manifold/smart" in shown["invalid"]
    resp = client.post("/v1/chat/completions", json={
        "model": "manifold/smart",
        "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 503             # not the one model running
    assert resp.json()["error"]["code"] == "alias_misconfigured"
    assert client.post("/v1/chat/completions", json={
        "model": "manifold/ok",
        "messages": [{"role": "user", "content": "x"}]}).status_code == 200


def test_changing_one_alias_keeps_the_others(client, mock_model):
    """The Settings page sent back all it had read: an alias saved meanwhile was
    gone, and so was every one that cannot be used right now (Phase 452)."""
    serve_model(client)
    gone = {"targets": ["api:gone"], "allow_paid": True}
    client.app.state.gateway._db.set_preferences("gateway", {
        "include_local_engines": True,
        "aliases": {"smart": gone, "old": {"targets": [MODEL], "allow_paid": False}}})

    def change(**body):
        return client.patch("/gateway/aliases", json=body)

    made = change(aliases={"manifold/new": {"targets": [MODEL]}})
    assert made.status_code == 200, made.text
    assert sorted(made.json()["aliases"]) == ["manifold/new", "old"]
    assert list(made.json()["invalid"]) == ["smart"] and made.json()["include_local_engines"]
    assert change(include_local_engines=False).json()["include_local_engines"] is False
    after = change(aliases={"old": None, "never-there": None}).json()
    assert (list(after["aliases"]), list(after["invalid"])) == (["manifold/new"], ["smart"])

    # What makes no sense changes nothing: not what is sent, nor together with the rest.
    for wrong in ({"aliases": {"a": {"targets": ["manifold/new"]}}}, {"aliases": []}, {"x": 1},
                  {"aliases": {MODEL: {"targets": [MODEL]}}}, {"include_local_engines": "no"}):
        assert change(**wrong).status_code == 422, wrong
    assert list(client.get("/gateway/aliases").json()["aliases"]) == ["manifold/new"]

    # One that cannot be used is put right, or taken away.
    assert "invalid" not in change(aliases={"smart": {"targets": [MODEL]}}).json()
    client.app.state.gateway._db.set_preferences("gateway", {"aliases": {"smart": gone}})
    assert change(aliases={"smart": None}).json() == {"aliases": {}, "include_local_engines": False}


def test_keepalives_can_be_turned_off_and_never_flood(
        tmp_path, mock_client, mock_storage, mock_sidecar, mock_model):
    """gateway.ping_seconds: 0 means no keep-alives, not one per event-loop
    pass; and a tiny positive value is floored to a second."""
    import app.gateway_api as gateway_api
    from types import SimpleNamespace
    for value, expected in ((0, None), (-5, None), (0.001, 1.0), (10, 10.0)):
        fake = SimpleNamespace(tunables=SimpleNamespace(ping_seconds=value))
        assert gateway_api.keepalive_seconds(fake) == expected
    app = fast_ping_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                        mock_model, ping_seconds=0)
    with TestClient(app) as client:
        serve_model(client)
        with client.stream("POST", "/v1/messages",
                           json=claude_code_request()) as resp:
            text = "".join(resp.iter_text())
        with client.stream("POST", "/v1/chat/completions", json={
                "model": MODEL, "stream": True,
                "messages": [{"role": "user", "content": "x"}]}) as resp:
            chat_text = "".join(resp.iter_text())
    assert "event: ping" not in text and "message_stop" in text
    assert ": keep-alive" not in chat_text and "[DONE]" in chat_text


def test_mock_mode_gateway_is_open_even_with_a_token_left_in_env(
        tmp_path, mock_storage, mock_sidecar, mock_model):
    """Real mode mints MANIFOLD_API_TOKEN into .env and it outlives the
    mode. Mock mode leaves every other route open, so /v1 must not be the
    one place that demands the token. A proxy key set on purpose still is
    enforced."""
    message = {"model": MODEL, "max_tokens": 8,
               "messages": [{"role": "user", "content": "hi"}]}

    def app_with(**overrides):
        return create_app(
            make_settings(tmp_path, api_token="left-over-token", **overrides),
            mock=True,
            storage_factory=lambda fs: mock_storage,
            sidecar_factory=lambda conn: mock_sidecar,
            model_client_factory=lambda conn: mock_model,
            env_path=tmp_path / ".env",
            research_keys_path=tmp_path / "research-keys.env",
            custom_templates_dir=tmp_path / "custom-templates",
        )

    with TestClient(app_with()) as client:
        assert client.get("/instances").status_code == 200      # open
        assert client.get("/v1/models").status_code == 200      # and so is /v1
        resp = client.post("/v1/messages/count_tokens", json=message)
        assert resp.status_code == 200
    with TestClient(app_with(proxy_api_key="s3cret")) as client:
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={
            "x-api-key": "s3cret"}).status_code == 200
        # The left-over API token is not a way in either: only the key.
        assert client.get("/v1/models", headers={
            "Authorization": "Bearer left-over-token"}).status_code == 401


def test_two_instances_serving_different_models_are_not_replicas(
        tmp_path, mock_client, mock_storage, mock_sidecar, mock_model):
    """One shared mock answers for every instance. Each instance must
    still list only its own model, or the gateway would balance requests
    for one model onto the other instance."""
    from app.config import Guardrails
    app = create_app(
        make_settings(tmp_path, guardrails=Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=4.00)),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
    )
    other = "meta-llama/Llama-3.1-8B-Instruct"
    with TestClient(app) as client:
        first = serve_model(client, MODEL)
        second = serve_model(client, other)
        models = {m["id"]: m["owned_by"]
                  for m in client.get("/v1/models").json()["data"]}
        assert models == {MODEL: f"manifold:{first[:12]}",
                          other: f"manifold:{second[:12]}"}
        for i in range(12):                 # many sessions, one answer each
            for model, instance in ((MODEL, first), (other, second)):
                resp = client.post("/v1/chat/completions", json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"s{i}"}]})
                assert resp.status_code == 200
                assert last_row(client)["instance_id"] == instance


# -- Phase 116 review, gap pass --------------------------------------------------------


def test_a_viewer_sees_that_a_request_failed_but_not_the_sentence(team):
    owner, viewer_token, _ = team
    owner.post("/v1/chat/completions", json={
        "model": "nope", "messages": [{"role": "user", "content": "x"}]})
    as_owner = owner.get("/gateway/metrics").json()["requests"][0]
    assert as_owner["error_code"] == "no_model_served"
    assert as_owner["error"].startswith("No model is being served")
    viewer = TestClient(owner.app)
    as_viewer = viewer.get("/gateway/metrics", headers={
        "Authorization": f"Bearer {viewer_token}"}).json()["requests"][0]
    assert as_viewer["error_code"] == "no_model_served"
    assert "error" not in as_viewer                 # absent, not blanked


def test_model_must_be_a_string_and_a_lone_surrogate_is_a_400(client,
                                                              mock_model):
    serve_model(client)
    for model in ([MODEL], {"id": MODEL}, 7):
        resp = client.post("/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": "x"}]})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_model"
    resp = client.post("/v1/messages", json={
        "model": [MODEL], "max_tokens": 5,
        "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 400 and resp.json()["type"] == "error"
    # A string cut mid-character is the client's 400, not a 500 (it used
    # to crash routing before any model was asked).
    resp = client.post(
        "/v1/chat/completions", content=(
            '{"model": "%s", "messages": [{"role": "user", "content": '
            '"cut mid-emoji \\ud83d"}]}' % MODEL).encode(),
        headers={"content-type": "application/json"})
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "invalid_unicode"


def test_metrics_since_at_the_edge_of_time_is_a_422(client):
    for since in ("0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"):
        assert client.get("/gateway/metrics",
                          params={"since": since}).status_code == 422


def test_a_taken_lora_name_is_a_409_and_unload_clears_the_engine_cache(
        client, mock_model):
    from app.subagent_engine import engine
    instance_id = serve_model(client)
    resp = client.post(f"/instances/{instance_id}/loras/load", json={
        "lora_name": instance_id, "lora_path": "/data/outputs/x"})
    assert resp.status_code == 409
    assert "instance id" in resp.json()["detail"]
    assert mock_model.lora_calls == []
    assert client.post(f"/instances/{instance_id}/loras/load",
                       json=LORA).status_code == 200
    engine.loaded_adapters.add((f"{instance_id}:8080", "coder"))
    try:
        assert client.post(f"/instances/{instance_id}/loras/unload",
                           json={"lora_name": "coder"}).status_code == 200
        assert (f"{instance_id}:8080", "coder") not in engine.loaded_adapters
    finally:
        engine.loaded_adapters.clear()


def test_the_response_store_evicts_only_what_it_must(tmp_path):
    from app.db import Database
    db = Database(str(tmp_path / "store.db"))
    try:
        def put(i, size, cap=None):
            db.put_gateway_response(
                f"resp_{i}", principal="p", model="m",
                messages=[{"role": "user", "content": "x" * size}],
                created_at=f"2026-12-10T12:00:{i:02d}+00:00",
                expires_at="2026-12-11T12:00:00+00:00", max_total_bytes=cap)

        for i in range(10):
            put(i, 1000)
        now = "2026-12-10T12:30:00+00:00"
        # One more, with room for about nine: only the oldest goes.
        put(10, 1000, cap=10_400)
        kept = [i for i in range(11)
                if db.get_gateway_response(f"resp_{i}", now=now)]
        assert kept == list(range(1, 11))
        # The newest is never evicted to make room for itself.
        put(11, 5000, cap=3000)
        assert db.get_gateway_response("resp_11", now=now) is not None
        # The size is tracked beside the text, and matches what is stored.
        row = db._execute("SELECT size_bytes, LENGTH(messages) AS n FROM "
                          "gateway_responses WHERE response_id = 'resp_11'"
                          ).fetchone()
        assert row["size_bytes"] == row["n"] > 5000
        # Text that cannot be UTF-8 (a lone surrogate) is still storable.
        db.put_gateway_response(
            "resp_s", principal="p", model="m",
            messages=[{"role": "user", "content": "cut \ud83d"}],
            created_at="2026-12-10T12:01:00+00:00",
            expires_at="2026-12-11T12:00:00+00:00")
        back = db.get_gateway_response("resp_s", now=now)
        assert back["messages"][0]["content"] == "cut \ud83d"
    finally:
        db.close()
