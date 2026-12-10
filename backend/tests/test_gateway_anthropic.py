"""Anthropic Messages API translation (Phase 116): the request a Claude
Code session sends becomes an OpenAI chat payload, and a local model's
reply becomes Anthropic content blocks and streaming events. Pure."""

import json

import pytest

from app.gateway_anthropic import (
    AnthropicRequestError,
    AnthropicStreamEncoder,
    UnparseableToolCall,
    anthropic_usage,
    context_overflow_message,
    error_body,
    error_type_for_status,
    message_from_canonical,
    stop_reason_for,
    to_openai,
)
from app.gateway_middleware import (
    ChatStreamNormalizer,
    Finish,
    MiddlewareOptions,
    ReasoningDelta,
    StreamError,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    Usage,
    declared_tools,
    normalize_completion,
    sse_data,
)

READ = {"name": "Read", "description": "Read a file.",
        "input_schema": {"type": "object",
                         "properties": {"file_path": {"type": "string"}},
                         "required": ["file_path"]}}
BASH = {"name": "Bash", "description": "Run a command.",
        "input_schema": {"type": "object",
                         "properties": {"command": {"type": "string"}},
                         "required": ["command"]},
        "cache_control": {"type": "ephemeral"}}


def claude_code_request(**overrides):
    """The shape Claude Code sends: system as cached text blocks, several
    tools, and a tool_use / tool_result round trip in the history."""
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "stream": True,
        "system": [
            {"type": "text", "text": "You are Claude Code.",
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Follow the project rules.",
             "cache_control": {"type": "ephemeral"}},
        ],
        "tools": [READ, BASH],
        "metadata": {"user_id": "user_abc_session_123"},
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>ctx</system-reminder>"},
                {"type": "text", "text": "What is in README.md?",
                 "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should read it.",
                 "signature": ""},
                {"type": "text", "text": "Let me read it."},
                {"type": "tool_use", "id": "toolu_01", "name": "Read",
                 "input": {"file_path": "README.md"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01",
                 "content": [{"type": "text", "text": "# Manifold"}]},
                {"type": "text", "text": "Now summarize."}]},
        ],
    }
    body.update(overrides)
    return body


# -- request translation ----------------------------------------------------------


def test_claude_code_request_shape_translates():
    t = to_openai(claude_code_request())
    p = t.payload
    assert t.stream is True
    assert p["model"] == "claude-sonnet-4-5" and p["max_tokens"] == 4096
    assert "stream" not in p
    assert p["messages"] == [
        {"role": "system",
         "content": "You are Claude Code.\n\nFollow the project rules."},
        {"role": "user",
         "content": "<system-reminder>ctx</system-reminder>\n\n"
                    "What is in README.md?"},
        {"role": "assistant", "content": "Let me read it.",
         "reasoning_content": "I should read it.",
         "tool_calls": [{"id": "toolu_01", "type": "function", "function": {
             "name": "Read", "arguments": '{"file_path": "README.md"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_01", "content": "# Manifold"},
        {"role": "user", "content": "Now summarize."},
    ]
    assert p["tools"] == [
        {"type": "function", "function": {
            "name": "Read", "description": "Read a file.",
            "parameters": READ["input_schema"]}},
        {"type": "function", "function": {
            "name": "Bash", "description": "Run a command.",
            "parameters": BASH["input_schema"]}},
    ]
    assert "cache_control" not in json.dumps(p)
    assert t.session_hint == "user_abc_session_123"
    assert t.dropped_tools == [] and t.notes == []


def test_translation_is_deterministic_for_prefix_caching():
    a = json.dumps(to_openai(claude_code_request()).payload)
    b = json.dumps(to_openai(claude_code_request()).payload)
    assert a == b
    # A later turn only APPENDS: the earlier messages are byte-identical.
    longer = claude_code_request()
    longer["messages"] = longer["messages"] + [
        {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
        {"role": "user", "content": "Thanks"}]
    first = to_openai(claude_code_request()).payload["messages"]
    second = to_openai(longer).payload["messages"]
    assert second[:len(first)] == first


def test_string_system_and_string_content():
    t = to_openai({"model": "m", "max_tokens": 10, "system": "Be brief.",
                   "messages": [{"role": "user", "content": "hi"}]})
    assert t.payload["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"}]
    assert t.stream is False and t.session_hint is None


def test_no_system_means_no_system_message():
    t = to_openai({"model": "m", "max_tokens": 10,
                   "messages": [{"role": "user", "content": "hi"}]})
    assert [m["role"] for m in t.payload["messages"]] == ["user"]


def test_mid_conversation_system_message_stays_in_place():
    t = to_openai({"model": "m", "max_tokens": 10, "system": "base",
                   "thinking": {"type": "adaptive"},
                   "output_config": {"effort": "high"},
                   "context_management": {"edits": []},
                   "messages": [
                       {"role": "user", "content": "a"},
                       {"role": "system", "content": [
                           {"type": "text", "text": "reminder"}]},
                       {"role": "user", "content": [
                           {"type": "tool_result", "tool_use_id": "t"}]}]})
    assert t.payload["messages"] == [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "a"},
        {"role": "system", "content": "reminder"},
        {"role": "tool", "tool_call_id": "t", "content": ""}]
    assert "chat_template_kwargs" not in t.payload


def test_images_become_image_url_parts():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png",
                                         "data": "AAAA"}},
            {"type": "image", "source": {"type": "url",
                                         "url": "https://x/y.png"}}]}]})
    assert t.payload["messages"][0]["content"] == [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]


def test_parallel_tool_results_stay_in_order_before_the_user_text():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "Read",
             "input": {"file_path": "1"}},
            {"type": "tool_use", "id": "b", "name": "Read", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "one"},
            {"type": "tool_result", "tool_use_id": "b", "content": [],
             "is_error": True},
            {"type": "text", "text": "continue"}]}]})
    msgs = t.payload["messages"]
    assert msgs[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "a", "type": "function",
         "function": {"name": "Read", "arguments": '{"file_path": "1"}'}},
        {"id": "b", "type": "function",
         "function": {"name": "Read", "arguments": "{}"}}]}
    assert msgs[2:] == [
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        # is_error with no content: the failure has to be in the words.
        {"role": "tool", "tool_call_id": "b",
         "content": "Error: the tool call failed and returned no output."},
        {"role": "user", "content": "continue"}]


def test_an_image_in_a_tool_result_moves_to_the_following_user_message():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "shot", "content": [
                {"type": "text", "text": "screenshot taken"},
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/png",
                                             "data": "BBBB"}}]}]}]})
    tool, user = t.payload["messages"]
    assert tool == {"role": "tool", "tool_call_id": "shot",
                    "content": "screenshot taken"}
    assert user["role"] == "user"
    assert user["content"][0] == {
        "type": "text", "text": "Image returned by tool call shot:"}
    assert user["content"][1]["image_url"]["url"].endswith("BBBB")


def test_plain_text_document_is_text_and_a_pdf_is_refused():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": [
            {"type": "document", "source": {"type": "text",
                                            "media_type": "text/plain",
                                            "data": "notes"}}]}]})
    assert t.payload["messages"][0]["content"] == "notes"
    with pytest.raises(AnthropicRequestError) as exc:
        to_openai({"model": "m", "max_tokens": 10, "messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {
                    "type": "base64", "media_type": "application/pdf",
                    "data": "JVBERi0="}}]}]})
    assert exc.value.status == 400 and "PDF" in exc.value.message


def test_redacted_thinking_is_dropped_and_empty_assistant_is_empty_text():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": [
            {"type": "redacted_thinking", "data": "opaque"}]},
        {"role": "user", "content": "b"}]})
    assert t.payload["messages"][1] == {"role": "assistant", "content": ""}


@pytest.mark.parametrize("choice,expected", [
    ({"type": "auto"}, "auto"),
    ({"type": "any"}, "required"),
    ({"type": "none"}, "none"),
    ({"type": "tool", "name": "Bash"},
     {"type": "function", "function": {"name": "Bash"}}),
])
def test_tool_choice_mapping(choice, expected):
    t = to_openai(claude_code_request(tool_choice=choice))
    assert t.payload["tool_choice"] == expected
    assert "parallel_tool_calls" not in t.payload


def test_disable_parallel_tool_use():
    t = to_openai(claude_code_request(
        tool_choice={"type": "auto", "disable_parallel_tool_use": True}))
    assert t.payload["parallel_tool_calls"] is False


def test_server_tools_are_left_out_and_named():
    t = to_openai(claude_code_request(tools=[
        READ, {"type": "web_search_20250305", "name": "web_search",
               "max_uses": 3}, {"type": "bash_20250124", "name": "bash"}]))
    assert [x["function"]["name"] for x in t.payload["tools"]] == ["Read"]
    assert t.dropped_tools == ["web_search_20250305", "bash_20250124"]
    assert any("web_search_20250305" in n for n in t.notes)


def test_forcing_a_tool_the_model_cannot_call_is_refused():
    with pytest.raises(AnthropicRequestError) as exc:
        to_openai(claude_code_request(
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            tool_choice={"type": "tool", "name": "web_search"}))
    assert "web_search" in exc.value.message
    with pytest.raises(AnthropicRequestError):
        to_openai(claude_code_request(tools=[], tool_choice={"type": "any"}))


def test_sampling_stop_and_thinking_params():
    t = to_openai(claude_code_request(
        temperature=0.2, top_p=0.9, top_k=40,
        stop_sequences=["</done>", ""],
        thinking={"type": "enabled", "budget_tokens": 8000}))
    p = t.payload
    assert (p["temperature"], p["top_p"], p["top_k"]) == (0.2, 0.9, 40)
    assert p["stop"] == ["</done>"] and t.stop_sequences == ["</done>"]
    assert p["chat_template_kwargs"] == {"enable_thinking": True}
    assert any("budget_tokens is not enforced" in n for n in t.notes)
    off = to_openai(claude_code_request(thinking={"type": "disabled"}))
    assert off.payload["chat_template_kwargs"] == {"enable_thinking": False}
    # Not asked either way: the model's own default, nothing sent.
    assert "chat_template_kwargs" not in to_openai(
        claude_code_request()).payload


def test_assistant_prefill_continues_the_final_message():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": "json please"},
        {"role": "assistant", "content": "{"}]})
    assert t.payload["continue_final_message"] is True
    assert t.payload["add_generation_prompt"] is False
    assert any("prefill" in n for n in t.notes)


@pytest.mark.parametrize("mutate,needle", [
    (lambda b: b.pop("model"), "model"),
    (lambda b: b.pop("max_tokens"), "max_tokens"),
    (lambda b: b.update(max_tokens=0), "max_tokens"),
    (lambda b: b.update(max_tokens=True), "max_tokens"),
    (lambda b: b.update(messages=[]), "messages"),
    (lambda b: b.update(messages=[{"role": "tool", "content": "x"}]), "role"),
    (lambda b: b.update(messages=[{"role": "user", "content": 7}]), "content"),
    (lambda b: b.update(messages=[{"role": "user", "content": [
        {"type": "search_result", "source": "x"}]}]), "search_result"),
    (lambda b: b.update(messages=[{"role": "assistant", "content": [
        {"type": "server_tool_use", "id": "s", "name": "web_search"}]}]),
     "server_tool_use"),
    (lambda b: b.update(messages=[{"role": "assistant", "content": [
        {"type": "tool_use", "id": "x", "name": "Read", "input": "str"}]}]),
     "input"),
    (lambda b: b.update(messages=[{"role": "user", "content": [
        {"type": "tool_result", "content": "x"}]}]), "tool_use_id"),
    (lambda b: b.update(tools="nope"), "tools"),
    (lambda b: b.update(tool_choice={"type": "sometimes"}), "tool_choice"),
    (lambda b: b.update(stop_sequences=[1]), "stop_sequences"),
    (lambda b: b.update(temperature="hot"), "temperature"),
    (lambda b: b.update(thinking={"type": "maybe"}), "thinking"),
    (lambda b: b.update(system=[{"type": "image"}]), "system"),
])
def test_bad_requests_are_400_and_say_which_field(mutate, needle):
    body = claude_code_request()
    mutate(body)
    with pytest.raises(AnthropicRequestError) as exc:
        to_openai(body)
    assert exc.value.status == 400
    assert needle in exc.value.message


def test_count_tokens_body_needs_no_max_tokens():
    body = claude_code_request()
    body.pop("max_tokens")
    t = to_openai(body, require_max_tokens=False)
    assert "max_tokens" not in t.payload
    with pytest.raises(AnthropicRequestError):
        to_openai("not a dict")


# -- errors ------------------------------------------------------------------------


def test_error_envelope_and_types():
    assert error_body(401, "bad key") == {
        "type": "error",
        "error": {"type": "authentication_error", "message": "bad key"}}
    assert [error_type_for_status(s) for s in
            (400, 403, 404, 413, 429, 500, 502, 503, 529, 418, 599)] == [
        "invalid_request_error", "permission_error", "not_found_error",
        "request_too_large", "rate_limit_error", "api_error", "api_error",
        "overloaded_error", "overloaded_error", "invalid_request_error",
        "api_error"]
    assert [error_type_for_status(s) for s in (402, 409, 504)] == [
        "billing_error", "conflict_error", "timeout_error"]
    assert error_body(500, "boom", request_id="req_1") == {
        "type": "error", "request_id": "req_1",
        "error": {"type": "api_error", "message": "boom"}}


def test_context_overflow_is_reworded_only_when_it_is_one():
    vllm = ("This model's maximum context length is 32768 tokens. However, "
            "you requested 40123 tokens (39099 in the messages, 1024 in the "
            "completion). Please reduce the length of the messages.")
    # N is the PROMPT's size when the prompt alone is over the limit.
    assert context_overflow_message(vllm) == (
        "prompt is too long: 39099 tokens > 32768 maximum")
    vague = "the request exceeds the available context size, try increasing it"
    assert context_overflow_message(vague).startswith("prompt is too long: ")
    assert context_overflow_message("CUDA out of memory") is None
    assert context_overflow_message("") is None


# -- usage and stop reasons ---------------------------------------------------------


def test_usage_splits_cache_reads_out_of_input_tokens():
    assert anthropic_usage(Usage(1000, 50, 900, None)) == {
        "input_tokens": 100, "output_tokens": 50,
        "cache_read_input_tokens": 900, "cache_creation_input_tokens": None}


def test_usage_is_null_where_the_server_said_nothing():
    assert anthropic_usage(Usage()) == {
        "input_tokens": None, "output_tokens": None,
        "cache_read_input_tokens": None, "cache_creation_input_tokens": None}
    assert anthropic_usage(Usage(1000, 50, None, None)) == {
        "input_tokens": 1000, "output_tokens": 50,
        "cache_read_input_tokens": None, "cache_creation_input_tokens": None}
    # A reported zero is real.
    assert anthropic_usage(Usage(10, 0, 0, None))["cache_read_input_tokens"] == 0
    # A cache count larger than the prompt is not believed.
    assert anthropic_usage(Usage(10, 1, 99, None)) == {
        "input_tokens": 10, "output_tokens": 1,
        "cache_read_input_tokens": None, "cache_creation_input_tokens": None}


@pytest.mark.parametrize("finish,has_calls,stop,expected", [
    ("stop", False, None, ("end_turn", None)),
    ("stop", False, "</done>", ("stop_sequence", "</done>")),
    ("stop", False, "<|im_end|>", ("end_turn", None)),   # not one WE asked for
    ("length", False, None, ("max_tokens", None)),
    ("length", True, None, ("max_tokens", None)),
    ("tool_calls", True, None, ("tool_use", None)),
    ("stop", True, None, ("tool_use", None)),
    ("content_filter", False, None, ("refusal", None)),
    (None, False, None, (None, None)),
    ("something_new", False, None, (None, None)),
])
def test_stop_reason_mapping(finish, has_calls, stop, expected):
    assert stop_reason_for(finish, has_tool_calls=has_calls,
                           stop_sequence=stop,
                           stop_sequences=["</done>"]) == expected


# -- whole message -------------------------------------------------------------------


def completion(message, finish="stop", usage=None):
    body = {"id": "chatcmpl-1", "model": "served", "created": 1,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return body


def opts(tools=(READ, BASH)):
    openai_tools = [{"type": "function", "function": {
        "name": t["name"], "parameters": t["input_schema"]}} for t in tools]
    return MiddlewareOptions(declared_tools=declared_tools(openai_tools),
                             id_seed="req")


def test_message_with_thinking_text_and_parallel_tool_use():
    canonical = normalize_completion(completion(
        {"role": "assistant", "reasoning_content": "two reads",
         "content": "Reading both.", "tool_calls": [
             {"id": "c1", "type": "function", "function": {
                 "name": "Read", "arguments": '{"file_path": "a"}'}},
             {"id": "c2", "type": "function", "function": {
                 "name": "Read", "arguments": '{"file_path": "b",}'}}]},
        finish="tool_calls",
        usage={"prompt_tokens": 200, "completion_tokens": 20,
               "prompt_tokens_details": {"cached_tokens": 150}}), opts())
    msg = message_from_canonical(canonical, message_id="msg_1",
                                 model="claude-sonnet-4-5")
    assert msg == {
        "id": "msg_1", "type": "message", "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [
            {"type": "thinking", "thinking": "two reads", "signature": ""},
            {"type": "text", "text": "Reading both."},
            {"type": "tool_use", "id": "c1", "name": "Read",
             "input": {"file_path": "a"}},
            {"type": "tool_use", "id": "c2", "name": "Read",
             "input": {"file_path": "b"}}],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 20,
                  "cache_read_input_tokens": 150,
                  "cache_creation_input_tokens": None}}


def test_plain_text_message_ends_the_turn():
    canonical = normalize_completion(completion(
        {"role": "assistant", "content": "<think>easy</think>4"}), opts())
    msg = message_from_canonical(canonical, message_id="msg_2", model="m")
    assert msg["content"] == [
        {"type": "thinking", "thinking": "easy", "signature": ""},
        {"type": "text", "text": "4"}]
    assert msg["stop_reason"] == "end_turn"
    assert msg["usage"]["input_tokens"] is None


def test_max_tokens_and_stop_sequence():
    cut = normalize_completion(completion(
        {"role": "assistant", "content": "partial"}, finish="length"))
    assert message_from_canonical(
        cut, message_id="m", model="m")["stop_reason"] == "max_tokens"
    body = completion({"role": "assistant", "content": "x"})
    body["choices"][0]["stop_reason"] = "</done>"
    stopped = message_from_canonical(
        normalize_completion(body), message_id="m", model="m",
        stop_sequences=["</done>"])
    assert (stopped["stop_reason"], stopped["stop_sequence"]) == (
        "stop_sequence", "</done>")


def test_an_unparseable_tool_call_is_an_error_never_an_empty_input():
    canonical = normalize_completion(completion(
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "Bash", "arguments": '{"command": "ls'}}]},
        finish="tool_calls"), opts())
    with pytest.raises(UnparseableToolCall) as exc:
        message_from_canonical(canonical, message_id="m", model="m")
    assert "Bash" in str(exc.value)


def test_empty_reply_has_empty_content():
    canonical = normalize_completion(completion(
        {"role": "assistant", "content": ""}))
    msg = message_from_canonical(canonical, message_id="m", model="m")
    assert msg["content"] == [] and msg["stop_reason"] == "end_turn"


# -- streaming -----------------------------------------------------------------------


def parse(events):
    """[(event name, data dict)] from encoded SSE strings; also asserts
    each one is a single well-formed event."""
    out = []
    for item in events:
        assert item.endswith("\n\n") and item.count("\n\n") == 1
        name_line, data_line = item.strip().split("\n")
        assert name_line.startswith("event: ")
        data = json.loads(sse_data(item))
        assert data["type"] == name_line[len("event: "):]
        out.append((data["type"], data))
    return out


def encode(events, **kw):
    enc = AnthropicStreamEncoder(message_id="msg_s", model="claude-x", **kw)
    out = enc.start()
    for e in events:
        out.extend(enc.feed(e))
    return parse(out)


def accumulate(parsed):
    """What an Anthropic SDK builds from the stream: the final message."""
    message = None
    partial = {}
    for name, data in parsed:
        if name == "message_start":
            message = json.loads(json.dumps(data["message"]))
        elif name == "content_block_start":
            assert data["index"] == len(message["content"])
            message["content"].append(json.loads(json.dumps(
                data["content_block"])))
            partial[data["index"]] = ""
        elif name == "content_block_delta":
            block = message["content"][data["index"]]
            delta = data["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] += delta["thinking"]
            elif delta["type"] == "input_json_delta":
                partial[data["index"]] += delta["partial_json"]
        elif name == "content_block_stop":
            block = message["content"][data["index"]]
            if block["type"] == "tool_use":
                raw = partial[data["index"]]
                block["input"] = json.loads(raw) if raw else {}
        elif name == "message_delta":
            message["stop_reason"] = data["delta"]["stop_reason"]
            message["stop_sequence"] = data["delta"]["stop_sequence"]
            for key, value in data["usage"].items():
                if value is not None:
                    message["usage"][key] = value
    return message


def call(index, name, arguments, *, id=None, parsed="auto"):
    return ToolCallEvent(ToolCall(
        index=index, id=id or f"call_{index}", name=name,
        arguments=arguments,
        parsed=json.loads(arguments) if parsed == "auto" else parsed))


def test_stream_text_only_event_sequence():
    parsed = encode([TextDelta("Hel"), TextDelta("lo"),
                     Finish("stop", None, Usage(12, 2, None, None))])
    assert [n for n, _ in parsed] == [
        "message_start", "content_block_start", "content_block_delta",
        "content_block_delta", "content_block_stop", "message_delta",
        "message_stop"]
    start = parsed[0][1]["message"]
    assert start["id"] == "msg_s" and start["model"] == "claude-x"
    assert start["content"] == [] and start["stop_reason"] is None
    assert start["usage"]["input_tokens"] is None      # not known yet
    assert parsed[1][1] == {"type": "content_block_start", "index": 0,
                            "content_block": {"type": "text", "text": ""}}
    assert parsed[2][1]["delta"] == {"type": "text_delta", "text": "Hel"}
    assert parsed[5][1] == {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"input_tokens": 12, "output_tokens": 2,
                  "cache_read_input_tokens": None,
                  "cache_creation_input_tokens": None}}
    assert parsed[6][1] == {"type": "message_stop"}


def test_stream_thinking_text_and_parallel_tools_accumulate_to_the_message():
    parsed = encode([
        ReasoningDelta("plan "), ReasoningDelta("it"),
        TextDelta("Reading."),
        call(0, "Read", '{"file_path": "a"}', id="c1"),
        call(1, "Bash", '{"command": "ls"}', id="c2"),
        Finish("tool_calls", None, Usage(300, 40, 250, None))])
    message = accumulate(parsed)
    assert message["content"] == [
        {"type": "thinking", "thinking": "plan it", "signature": ""},
        {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "c1", "name": "Read",
         "input": {"file_path": "a"}},
        {"type": "tool_use", "id": "c2", "name": "Bash",
         "input": {"command": "ls"}}]
    assert message["stop_reason"] == "tool_use"
    assert message["usage"] == {
        "input_tokens": 50, "output_tokens": 40,
        "cache_read_input_tokens": 250, "cache_creation_input_tokens": None}
    # Blocks are strictly sequential: every start is closed before the next.
    names = [n for n, _ in parsed]
    open_blocks = 0
    for n in names:
        if n == "content_block_start":
            assert open_blocks == 0
            open_blocks += 1
        elif n == "content_block_stop":
            open_blocks -= 1
    assert open_blocks == 0
    indexes = [d["index"] for n, d in parsed if n == "content_block_start"]
    assert indexes == [0, 1, 2, 3]


def test_stream_tool_block_is_start_one_json_delta_stop():
    parsed = encode([call(0, "Bash", '{"command": "ls -la"}', id="c9"),
                     Finish("tool_calls", None, Usage())])
    assert parsed[1][1]["content_block"] == {
        "type": "tool_use", "id": "c9", "name": "Bash", "input": {}}
    assert parsed[2][1]["delta"] == {
        "type": "input_json_delta", "partial_json": '{"command": "ls -la"}'}
    assert parsed[3][0] == "content_block_stop"
    assert parsed[4][1]["delta"]["stop_reason"] == "tool_use"
    assert parsed[4][1]["usage"]["output_tokens"] is None


def test_stream_text_after_a_tool_call_opens_a_new_text_block():
    parsed = encode([TextDelta("a"), call(0, "Bash", '{"command": "x"}'),
                     TextDelta("b"), Finish("tool_calls", None, Usage())])
    message = accumulate(parsed)
    assert [b["type"] for b in message["content"]] == [
        "text", "tool_use", "text"]


def test_stream_unparseable_tool_call_ends_in_an_error_event():
    enc = AnthropicStreamEncoder(message_id="m", model="m")
    out = enc.start() + enc.feed(TextDelta("ok"))
    out += enc.feed(call(0, "Bash", '{"command": "ls', parsed=None))
    parsed = parse(out)
    assert parsed[-1][0] == "error"
    assert parsed[-1][1]["error"]["type"] == "api_error"
    assert "Bash" in parsed[-1][1]["error"]["message"]
    # Terminal: nothing after it, not even the Finish.
    assert enc.feed(Finish("tool_calls", None, Usage())) == []
    assert enc.feed(TextDelta("late")) == []
    assert not any(n == "message_stop" for n, _ in parsed)


def test_stream_upstream_error_event_shape():
    parsed = encode([TextDelta("par"), StreamError("connection reset")])
    assert parsed[-1] == ("error", {
        "type": "error",
        "error": {"type": "api_error", "message": "connection reset"}})


def test_stream_stop_sequence_and_max_tokens():
    parsed = encode([TextDelta("x"), Finish("stop", "</done>", Usage())],
                    stop_sequences=["</done>"])
    assert parsed[-2][1]["delta"] == {"stop_reason": "stop_sequence",
                                      "stop_sequence": "</done>"}
    parsed = encode([TextDelta("x"), Finish("length", None, Usage())])
    assert parsed[-2][1]["delta"]["stop_reason"] == "max_tokens"


def test_ping_is_a_well_formed_event():
    assert AnthropicStreamEncoder.ping() == 'event: ping\ndata: {"type":"ping"}\n\n'


def test_end_to_end_upstream_chunks_to_anthropic_stream():
    """Raw model-server chunks (inline think, a leaked tool call, usage at
    the end) through the normalizer and the encoder."""
    leaked = ('<tool_call>{"name": "Read", "arguments": '
              '{"file_path": "README.md"}}</tool_call>')
    content = f"<think>read the file</think>\nOn it.\n{leaked}"

    def chunk(delta=None, finish=None, usage=None):
        body = {"id": "chatcmpl-1", "model": "served", "created": 1,
                "choices": [] if delta is None and finish is None else [
                    {"index": 0, "delta": delta or {},
                     "finish_reason": finish}]}
        if usage:
            body["usage"] = usage
        return body

    norm = ChatStreamNormalizer(opts())
    enc = AnthropicStreamEncoder(message_id="msg_e2e", model="claude-x")
    out = enc.start()
    for i in range(0, len(content), 7):
        for event in norm.feed_chunk(chunk({"content": content[i:i + 7]})):
            out.extend(enc.feed(event))
    for event in norm.feed_chunk(chunk({}, "stop")) + norm.feed_chunk(
            chunk(usage={"prompt_tokens": 90, "completion_tokens": 30})):
        out.extend(enc.feed(event))
    norm.done = True
    for event in norm.finish():
        out.extend(enc.feed(event))
    message = accumulate(parse(out))
    assert message["content"][0] == {
        "type": "thinking", "thinking": "read the file", "signature": ""}
    assert message["content"][1] == {"type": "text", "text": "On it."}
    assert message["content"][2]["type"] == "tool_use"
    assert message["content"][2]["name"] == "Read"
    assert message["content"][2]["input"] == {"file_path": "README.md"}
    assert message["stop_reason"] == "tool_use"
    assert message["usage"]["input_tokens"] == 90
    assert message["usage"]["output_tokens"] == 30
    assert norm.repairs == 1


# -- Phase 116 review, second round -------------------------------------------------


def test_structured_output_and_strict_tools_are_passed_on():
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"]}
    t = to_openai({"model": "m", "max_tokens": 10,
                   "output_config": {"format": {"type": "json_schema",
                                                "schema": schema}},
                   "tools": [{**READ, "strict": True}],
                   "messages": [{"role": "user", "content": "x"}]})
    assert t.payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": schema}}
    assert t.payload["tools"][0]["function"]["strict"] is True
    # An effort-only output_config (what Claude Code usually sends) asks
    # for nothing here.
    plain = to_openai(claude_code_request(output_config={"effort": "high"}))
    assert "response_format" not in plain.payload
    with pytest.raises(AnthropicRequestError) as exc:
        to_openai(claude_code_request(
            output_config={"format": {"type": "grammar"}}))
    assert "output_config.format" in exc.value.message


def test_tool_search_references_and_failed_tools_are_readable():
    t = to_openai({"model": "m", "max_tokens": 10, "messages": [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "s", "content": [
                {"type": "tool_reference", "tool_name": "mcp__gh__list"},
                {"type": "tool_reference", "tool_name": "mcp__gh__get"}]},
            {"type": "tool_result", "tool_use_id": "f", "is_error": True,
             "content": "file not found"},
            {"type": "tool_result", "tool_use_id": "g", "is_error": True,
             "content": "Error: exit status 1"},
            {"type": "tool_result", "tool_use_id": "ok", "is_error": False,
             "content": "fine"}]}]})
    assert [m["content"] for m in t.payload["messages"]] == [
        "Tool available: mcp__gh__list\nTool available: mcp__gh__get",
        "Error: file not found",
        "Error: exit status 1",              # already says so: unchanged
        "fine"]


def test_overflow_numbers_tell_a_long_prompt_from_a_large_max_tokens():
    from app.gateway_anthropic import parse_context_overflow
    fits = ("This model's maximum context length is 32768 tokens. However, "
            "you requested 40000 tokens (8000 in the messages, 32000 in the "
            "completion).")
    assert parse_context_overflow(fits) == {
        "limit": 32768, "prompt": 8000, "completion": 32000, "total": 40000}
    # The prompt fits: N is the total the server counted, not a prompt
    # size that would be untrue.
    assert context_overflow_message(fits) == (
        "prompt is too long: 40000 tokens > 32768 maximum")
    sglang = ("Requested token count exceeds the model's maximum context "
              "length of 32768 tokens. You requested a total of 33000 "
              "tokens: 1000 tokens from the input messages and 32000 "
              "tokens for the completion.")
    assert parse_context_overflow(sglang) == {
        "limit": 32768, "prompt": 1000, "completion": 32000, "total": 33000}
    assert parse_context_overflow("CUDA out of memory") is None
