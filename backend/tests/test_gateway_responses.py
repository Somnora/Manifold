"""OpenAI Responses API translation (Phase 116): the request Codex CLI or
the Agents SDK sends becomes a chat payload, and a local model's reply
becomes a Response object and response.* streaming events. Pure."""

import json

import pytest

from app.gateway_middleware import (
    Finish,
    ReasoningDelta,
    StreamError,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    Usage,
    normalize_completion,
    sse_data,
)
from app.gateway_responses import (
    ResponsesRequestError,
    ResponsesStreamEncoder,
    response_from_canonical,
    responses_usage,
    to_openai,
)

SHELL = {"type": "function", "name": "shell", "description": "Run a command.",
         "strict": False,
         "parameters": {"type": "object",
                        "properties": {"command": {"type": "array",
                                                   "items": {"type": "string"}}},
                        "required": ["command"]}}


def codex_request(**overrides):
    """The shape Codex CLI sends: instructions, typed message items, a
    function_call / function_call_output round trip, function tools."""
    body = {
        "model": "gpt-5-codex",
        "instructions": "You are Codex.",
        "input": [
            {"type": "message", "role": "developer", "content": [
                {"type": "input_text", "text": "<permissions>workspace</permissions>"}]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "<environment_context>cwd</environment_context>"},
                {"type": "input_text", "text": "list the files"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [
                {"type": "summary_text", "text": "Need ls."}],
             "encrypted_content": "gAAAA"},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1",
             "name": "shell", "arguments": '{"command":["ls"]}'},
            {"type": "function_call_output", "call_id": "call_1",
             "output": "README.md\nsrc"},
        ],
        "tools": [SHELL, {"type": "web_search"}],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "store": False,
        "stream": True,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "conv-42",
    }
    body.update(overrides)
    return body


# -- request translation ----------------------------------------------------------


def test_codex_request_shape_translates():
    t = to_openai(codex_request())
    p = t.payload
    assert (t.stream, t.store, t.cache_key) == (True, False, "conv-42")
    assert p["model"] == "gpt-5-codex" and "stream" not in p
    assert p["messages"] == [
        {"role": "system",
         "content": "You are Codex.\n\n<permissions>workspace</permissions>"},
        {"role": "user",
         "content": "<environment_context>cwd</environment_context>\n\n"
                    "list the files"},
        {"role": "assistant", "content": None,
         "reasoning_content": "Need ls.",
         "tool_calls": [{"id": "call_1", "type": "function", "function": {
             "name": "shell", "arguments": '{"command":["ls"]}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "README.md\nsrc"},
    ]
    assert p["tools"] == [{"type": "function", "function": {
        "name": "shell", "description": "Run a command.",
        "parameters": SHELL["parameters"]}}]
    assert p["tool_choice"] == "auto"
    assert p["parallel_tool_calls"] is False
    assert p["reasoning_effort"] == "medium"
    assert t.dropped_tools == ["web_search"]
    assert any("web_search" in n for n in t.notes)
    # What this request adds to a stored conversation: its developer
    # message too (it survives previous_response_id), but NOT the top-level
    # instructions.
    assert t.new_messages == [
        {"role": "system", "content": "<permissions>workspace</permissions>"},
        *p["messages"][1:]]
    assert "_open" not in json.dumps(p)


def test_string_input_and_defaults():
    t = to_openai({"model": "m", "input": "hello"})
    assert t.payload == {"model": "m",
                         "messages": [{"role": "user", "content": "hello"}]}
    assert (t.stream, t.store, t.cache_key) == (False, True, None)
    assert t.echo["tool_choice"] == "auto" and t.echo["tools"] == []
    assert t.echo["text"] == {"format": {"type": "text"}}


def test_easy_messages_without_type():
    t = to_openai({"model": "m", "input": [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "output_text", "text": "hello"}]},
        {"role": "user", "content": "again"}]})
    assert t.payload["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"}]


def test_a_later_developer_message_stays_in_place():
    t = to_openai({"model": "m", "instructions": "base", "input": [
        {"role": "user", "content": "a"},
        {"role": "developer", "content": "mid-conversation note"},
        {"role": "user", "content": "b"}]})
    assert [m["role"] for m in t.payload["messages"]] == [
        "system", "user", "system", "user"]
    assert t.payload["messages"][0]["content"] == "base"


def test_previous_messages_sit_between_system_and_new_input():
    previous = [{"role": "user", "content": "first"},
                {"role": "assistant", "content": "answer"}]
    t = to_openai({"model": "m", "instructions": "new rules",
                   "input": "second", "previous_response_id": "resp_a"},
                  previous_messages=previous)
    assert t.payload["messages"] == [
        {"role": "system", "content": "new rules"},
        *previous, {"role": "user", "content": "second"}]
    assert t.new_messages == [{"role": "user", "content": "second"}]
    assert t.echo["previous_response_id"] == "resp_a"


def test_parallel_function_calls_share_one_assistant_message():
    t = to_openai({"model": "m", "input": [
        {"role": "user", "content": "go"},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Running both."}]},
        {"type": "function_call", "call_id": "a", "name": "shell",
         "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "shell",
         "arguments": '{"command":["pwd"]}'},
        {"type": "function_call_output", "call_id": "a", "output": "1"},
        {"type": "function_call_output", "call_id": "b", "output": "2"}]})
    msgs = t.payload["messages"]
    assert msgs[1]["content"] == "Running both."
    assert [c["id"] for c in msgs[1]["tool_calls"]] == ["a", "b"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool"]


def test_images_and_structured_tool_output():
    t = to_openai({"model": "m", "input": [
        {"role": "user", "content": [
            {"type": "input_text", "text": "see"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA"}]},
        {"type": "function_call", "call_id": "v", "name": "view",
         "arguments": "{}"},
        {"type": "function_call_output", "call_id": "v", "output": [
            {"type": "input_text", "text": "captured"},
            {"type": "input_image", "image_url": "https://x/s.png"}]}]})
    msgs = t.payload["messages"]
    assert msgs[0]["content"] == [
        {"type": "text", "text": "see"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    assert msgs[2] == {"role": "tool", "tool_call_id": "v",
                       "content": "captured"}
    assert msgs[3]["role"] == "user"
    assert msgs[3]["content"][0]["text"] == "Image returned by tool call v:"
    assert msgs[3]["content"][1]["image_url"]["url"] == "https://x/s.png"


def test_reasoning_text_wins_over_summary_and_orphans_are_dropped():
    t = to_openai({"model": "m", "input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "summary": [{"type": "summary_text",
                                           "text": "short"}],
         "content": [{"type": "reasoning_text", "text": "the full thought"}]},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q2"},
        {"type": "reasoning", "summary": [], "encrypted_content": "x"}]})
    msgs = t.payload["messages"]
    assert msgs[1] == {"role": "assistant", "content": "a",
                       "reasoning_content": "the full thought"}
    assert len(msgs) == 3


@pytest.mark.parametrize("choice,expected", [
    ("auto", "auto"), ("none", "none"), ("required", "required"),
    ({"type": "function", "name": "shell"},
     {"type": "function", "function": {"name": "shell"}}),
])
def test_tool_choice_mapping(choice, expected):
    assert to_openai(codex_request(tool_choice=choice)).payload[
        "tool_choice"] == expected


def test_sampling_limits_and_structured_output():
    t = to_openai({"model": "m", "input": "x", "max_output_tokens": 256,
                   "temperature": 0.1, "top_p": 0.5,
                   "text": {"format": {"type": "json_schema", "name": "out",
                                       "strict": True,
                                       "schema": {"type": "object"}}}})
    p = t.payload
    assert (p["max_tokens"], p["temperature"], p["top_p"]) == (256, 0.1, 0.5)
    assert p["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "out", "schema": {"type": "object"}, "strict": True}}
    assert t.echo["max_output_tokens"] == 256
    obj = to_openai({"model": "m", "input": "x",
                     "text": {"format": {"type": "json_object"}}})
    assert obj.payload["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("mutate,needle", [
    (lambda b: b.pop("model"), "model"),
    (lambda b: b.pop("input"), "input"),
    (lambda b: b.update(input=7), "input"),
    (lambda b: b.update(input=["str"]), "input"),
    (lambda b: b.update(input=[{"type": "item_reference", "id": "x"}]),
     "item_reference"),
    (lambda b: b.update(input=[{"type": "local_shell_call"}]),
     "local_shell_call"),
    (lambda b: b.update(input=[{"role": "tool", "content": "x"}]), "role"),
    (lambda b: b.update(input=[{"role": "user", "content": [
        {"type": "input_file", "file_id": "f"}]}]), "input_file"),
    (lambda b: b.update(input=[{"role": "user", "content": [
        {"type": "input_image", "file_id": "f"}]}]), "image_url"),
    (lambda b: b.update(input=[{"type": "function_call", "name": "shell",
                                "arguments": "{}"}]), "call_id"),
    (lambda b: b.update(input=[{"type": "function_call", "call_id": "c",
                                "name": "shell", "arguments": {}}]),
     "arguments"),
    (lambda b: b.update(input=[{"type": "function_call_output",
                                "call_id": "c"}]), "output"),
    (lambda b: b.update(tools="x"), "tools"),
    (lambda b: b.update(tool_choice={"type": "web_search"}), "tool_choice"),
    (lambda b: b.update(tool_choice={"type": "function", "name": "nope"}),
     "nope"),
    (lambda b: b.update(tools=[{"type": "web_search"}],
                        tool_choice="required"), "required"),
    (lambda b: b.update(max_output_tokens=0), "max_output_tokens"),
    (lambda b: b.update(temperature="x"), "temperature"),
    (lambda b: b.update(instructions=["x"]), "instructions"),
    (lambda b: b.update(background=True), "background"),
    (lambda b: b.update(conversation="conv_1"), "conversation"),
    (lambda b: b.update(prompt={"id": "pmpt_1"}), "prompt"),
    (lambda b: b.update(text={"format": {"type": "grammar"}}), "format"),
])
def test_bad_requests_are_400_and_say_what(mutate, needle):
    body = codex_request()
    mutate(body)
    with pytest.raises(ResponsesRequestError) as exc:
        to_openai(body)
    assert exc.value.status == 400
    assert needle in exc.value.message


# -- usage --------------------------------------------------------------------------


def test_usage_only_when_both_sides_were_reported():
    assert responses_usage(Usage()) is None
    assert responses_usage(Usage(10, None, None, None)) is None
    assert responses_usage(Usage(None, 5, None, None)) is None
    assert responses_usage(Usage(10, 5, None, None)) == {
        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert responses_usage(Usage(10, 5, 8, 2)) == {
        "input_tokens": 10, "input_tokens_details": {"cached_tokens": 8},
        "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 2},
        "total_tokens": 15}
    # A measured zero is reported as zero.
    assert responses_usage(Usage(10, 5, 0, None))[
        "input_tokens_details"] == {"cached_tokens": 0}


# -- whole response -------------------------------------------------------------------


def completion(message, finish="stop", usage=None):
    body = {"id": "chatcmpl-1", "model": "served", "created": 1,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return body


def build(message, finish="stop", usage=None, **kw):
    t = to_openai(codex_request())
    return response_from_canonical(
        normalize_completion(completion(message, finish, usage)),
        response_id="resp_abc", created_at=1700000000, model="gpt-5-codex",
        echo=t.echo, store=kw.get("store", False))


def test_response_object_with_reasoning_message_and_function_calls():
    resp = build(
        {"role": "assistant", "reasoning_content": "ls first",
         "content": "Listing.", "tool_calls": [
             {"id": "call_9", "type": "function", "function": {
                 "name": "shell", "arguments": '{"command":["ls"]}'}}]},
        finish="tool_calls",
        usage={"prompt_tokens": 100, "completion_tokens": 12,
               "prompt_tokens_details": {"cached_tokens": 64}})
    assert resp["id"] == "resp_abc" and resp["object"] == "response"
    assert resp["status"] == "completed" and resp["error"] is None
    assert resp["model"] == "gpt-5-codex" and resp["created_at"] == 1700000000
    assert resp["output"] == [
        {"type": "reasoning", "id": "rs_abc_0", "summary": [],
         "content": [{"type": "reasoning_text", "text": "ls first"}]},
        {"type": "message", "id": "msg_abc_1", "status": "completed",
         "role": "assistant", "content": [
             {"type": "output_text", "text": "Listing.", "annotations": [], "logprobs": []}]},
        {"type": "function_call", "id": "fc_abc_2", "call_id": "call_9",
         "name": "shell", "arguments": '{"command":["ls"]}',
         "status": "completed"}]
    assert resp["usage"] == {
        "input_tokens": 100, "input_tokens_details": {"cached_tokens": 64},
        "output_tokens": 12, "total_tokens": 112}
    assert resp["instructions"] == "You are Codex."
    assert resp["tools"] == [SHELL]            # only what the model was offered
    assert resp["parallel_tool_calls"] is False
    assert resp["reasoning"] == {"effort": "medium", "summary": None}
    assert resp["store"] is False


def test_truncated_reply_is_incomplete_and_unreported_usage_is_null():
    resp = build({"role": "assistant", "content": "partial"}, finish="length")
    assert resp["status"] == "incomplete"
    assert resp["incomplete_details"] == {"reason": "max_output_tokens"}
    assert resp["usage"] is None


def test_unparseable_function_arguments_stay_a_string():
    resp = build({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {
            "name": "shell", "arguments": '{"command": ["ls"'}}]},
        finish="tool_calls")
    assert resp["output"][0]["arguments"] == '{"command": ["ls"'


# -- streaming -----------------------------------------------------------------------


def parse(events):
    out = []
    for item in events:
        assert item.endswith("\n\n") and item.count("\n\n") == 1
        name_line, _ = item.strip().split("\n")
        data = json.loads(sse_data(item))
        assert name_line == f"event: {data['type']}"
        out.append(data)
    assert [d["sequence_number"] for d in out] == list(range(len(out)))
    return out


def encoder():
    t = to_openai(codex_request())
    return ResponsesStreamEncoder(response_id="resp_abc",
                                  created_at=1700000000, model="gpt-5-codex",
                                  echo=t.echo, store=False)


def encode(events):
    enc = encoder()
    out = enc.start()
    for e in events:
        out.extend(enc.feed(e))
    return parse(out), enc


def call(index, arguments, *, id="call_1", name="shell"):
    try:
        parsed = json.loads(arguments)
    except ValueError:
        parsed = None
    return ToolCallEvent(ToolCall(index=index, id=id, name=name,
                                  arguments=arguments, parsed=parsed))


def test_stream_text_event_sequence():
    events, enc = encode([TextDelta("Hel"), TextDelta("lo"),
                          Finish("stop", None, Usage(9, 2, None, None))])
    assert [e["type"] for e in events] == [
        "response.created", "response.in_progress",
        "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.delta",
        "response.output_text.done", "response.content_part.done",
        "response.output_item.done", "response.completed"]
    created = events[0]["response"]
    assert created["status"] == "in_progress" and created["output"] == []
    assert created["usage"] is None and created["id"] == "resp_abc"
    added = events[2]
    assert added["output_index"] == 0
    assert added["item"] == {"type": "message", "id": "msg_abc_0",
                             "status": "in_progress", "role": "assistant",
                             "content": []}
    assert events[3]["part"] == {"type": "output_text", "text": "",
                                 "annotations": [], "logprobs": []}
    assert events[4] | {"sequence_number": 0} == {
        "type": "response.output_text.delta", "sequence_number": 0,
        "item_id": "msg_abc_0", "output_index": 0, "content_index": 0,
        "delta": "Hel", "logprobs": []}
    assert events[6]["text"] == "Hello"
    done = events[8]["item"]
    assert done["status"] == "completed"
    assert done["content"] == [{"type": "output_text", "text": "Hello",
                                "annotations": [], "logprobs": []}]
    final = events[9]["response"]
    assert final["status"] == "completed" and final["output"] == [done]
    assert final["usage"] == {"input_tokens": 9, "output_tokens": 2,
                              "total_tokens": 11}
    assert enc.final == final


def test_stream_reasoning_message_and_two_function_calls():
    events, enc = encode([
        ReasoningDelta("think "), ReasoningDelta("hard"),
        TextDelta("Running."),
        call(0, '{"command":["ls"]}', id="call_a"),
        call(1, '{"command":["pwd"]}', id="call_b"),
        Finish("tool_calls", None, Usage(50, 20, 40, 5))])
    done_items = [e["item"] for e in events
                  if e["type"] == "response.output_item.done"]
    assert [i["type"] for i in done_items] == [
        "reasoning", "message", "function_call", "function_call"]
    assert done_items[0] == {
        "type": "reasoning", "id": "rs_abc_0", "summary": [],
        "content": [{"type": "reasoning_text", "text": "think hard"}]}
    assert done_items[2] == {
        "type": "function_call", "id": "fc_abc_2", "call_id": "call_a",
        "name": "shell", "arguments": '{"command":["ls"]}',
        "status": "completed"}
    # Every item's events carry its own output_index, in order.
    added = [e["output_index"] for e in events
             if e["type"] == "response.output_item.added"]
    done = [e["output_index"] for e in events
            if e["type"] == "response.output_item.done"]
    assert added == done == [0, 1, 2, 3]
    deltas = [e for e in events
              if e["type"] == "response.function_call_arguments.delta"]
    assert [(d["item_id"], d["output_index"], d["delta"]) for d in deltas] == [
        ("fc_abc_2", 2, '{"command":["ls"]}'),
        ("fc_abc_3", 3, '{"command":["pwd"]}')]
    args_done = [e for e in events
                 if e["type"] == "response.function_call_arguments.done"]
    assert args_done[0]["arguments"] == '{"command":["ls"]}'
    assert args_done[0]["name"] == "shell"
    reasoning = [e for e in events
                 if e["type"] == "response.reasoning_text.delta"]
    assert "".join(e["delta"] for e in reasoning) == "think hard"
    assert all(e["item_id"] == "rs_abc_0" and e["output_index"] == 0
               for e in reasoning)
    final = events[-1]
    assert final["type"] == "response.completed"
    assert final["response"]["output"] == done_items
    assert final["response"]["usage"] == {
        "input_tokens": 50, "input_tokens_details": {"cached_tokens": 40},
        "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 5},
        "total_tokens": 70}


def test_stream_added_item_for_a_function_call_starts_empty():
    events, _ = encode([call(0, '{"command":["ls"]}'),
                        Finish("tool_calls", None, Usage())])
    added = next(e for e in events
                 if e["type"] == "response.output_item.added")
    assert added["item"] == {
        "type": "function_call", "id": "fc_abc_0", "call_id": "call_1",
        "name": "shell", "arguments": "", "status": "in_progress"}


def test_stream_truncation_ends_with_response_incomplete():
    events, enc = encode([TextDelta("par"), Finish("length", None, Usage())])
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["status"] == "incomplete"
    assert events[-1]["response"]["incomplete_details"] == {
        "reason": "max_output_tokens"}
    assert events[-1]["response"]["usage"] is None
    assert enc.feed(TextDelta("late")) == []


def test_stream_error_is_response_failed_and_terminal():
    events, enc = encode([TextDelta("par"), StreamError("connection reset")])
    assert events[-1]["type"] == "response.failed"
    failed = events[-1]["response"]
    assert failed["status"] == "failed"
    assert failed["error"] == {"code": "server_error",
                               "message": "connection reset"}
    # The text that did arrive is closed out and kept.
    assert failed["output"][0]["content"][0]["text"] == "par"
    assert enc.feed(Finish("stop", None, Usage())) == []
    assert enc.error("again") == []


def test_stream_and_whole_response_agree():
    events, enc = encode([
        ReasoningDelta("why"), TextDelta("Because."),
        call(0, '{"command":["ls"]}', id="call_9"),
        Finish("tool_calls", None, Usage(7, 3, None, None))])
    whole = build(
        {"role": "assistant", "reasoning_content": "why",
         "content": "Because.", "tool_calls": [
             {"id": "call_9", "type": "function", "function": {
                 "name": "shell", "arguments": '{"command":["ls"]}'}}]},
        finish="tool_calls",
        usage={"prompt_tokens": 7, "completion_tokens": 3})
    assert enc.final == whole


# -- Phase 116 review fixes ----------------------------------------------------------


def test_system_messages_in_input_survive_a_chain_and_instructions_do_not():
    first = to_openai({"model": "m", "instructions": "Be brief.", "input": [
        {"role": "system", "content": "You are a pirate."},
        {"role": "user", "content": "hello"}]})
    assert first.payload["messages"] == [
        {"role": "system", "content": "Be brief.\n\nYou are a pirate."},
        {"role": "user", "content": "hello"}]
    stored = first.new_messages + [{"role": "assistant", "content": "Arr."}]
    assert stored[0] == {"role": "system", "content": "You are a pirate."}

    second = to_openai({"model": "m", "input": "and again",
                        "previous_response_id": "resp_1"},
                       previous_messages=stored)
    assert second.payload["messages"] == [
        {"role": "system", "content": "You are a pirate."},     # kept
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Arr."},
        {"role": "user", "content": "and again"}]

    # A developer message that opens a LATER turn stays at that turn: it
    # is not moved in front of history the model server has already cached.
    third = to_openai({"model": "m", "previous_response_id": "resp_2",
                       "input": [{"role": "developer", "content": "Now terse."},
                                 {"role": "user", "content": "more"}]},
                      previous_messages=stored)
    roles = [m["role"] for m in third.payload["messages"]]
    assert roles == ["system", "user", "assistant", "system", "user"]
    assert third.payload["messages"][0]["content"] == "You are a pirate."
    assert third.payload["messages"][3]["content"] == "Now terse."
    assert third.payload["messages"][:3] == second.payload["messages"][:3]


MCP_NAMESPACE = {
    "type": "namespace", "name": "mcp__github",
    "description": "Tools in the mcp__github namespace.",
    "tools": [
        {"type": "function", "name": "mcp__github__list_issues",
         "description": "List issues.",
         "parameters": {"type": "object",
                        "properties": {"repo": {"type": "string"}},
                        "required": ["repo"]}},
        {"type": "custom", "name": "mcp__github__patch",
         "format": {"type": "grammar"}}]}


def test_namespace_tools_are_offered_and_calls_come_back_with_the_namespace():
    t = to_openai(codex_request(tools=[SHELL, MCP_NAMESPACE,
                                       {"type": "web_search"}]))
    names = [x["function"]["name"] for x in t.payload["tools"]]
    assert names == ["shell", "mcp__github__list_issues"]
    assert t.namespaces == {"mcp__github__list_issues": "mcp__github"}
    assert t.dropped_tools == ["mcp__github/custom", "web_search"]

    completion = {"id": "c", "model": "m", "choices": [{
        "index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {
                "name": "mcp__github__list_issues",
                "arguments": '{"repo": "a/b"}'}},
            {"id": "call_2", "type": "function", "function": {
                "name": "shell", "arguments": '{"command": ["ls"]}'}}]}}]}
    response = response_from_canonical(
        normalize_completion(completion), response_id="resp_x",
        created_at=1, model="m", echo=t.echo, store=False)
    first, second = response["output"]
    assert first["namespace"] == "mcp__github"
    assert first["name"] == "mcp__github__list_issues"
    assert "namespace" not in second                  # a plain function
    assert "_namespaces" not in response
    assert response["tools"][1] == MCP_NAMESPACE      # echoed as sent

    enc = ResponsesStreamEncoder(response_id="resp_x", created_at=1,
                                 model="m", echo=t.echo, store=False)
    events = parse(enc.start() + enc.feed(ToolCallEvent(ToolCall(
        index=0, id="call_1", name="mcp__github__list_issues",
        arguments='{"repo": "a/b"}', parsed={"repo": "a/b"}))))
    items = [e["item"] for e in events if "item" in e]
    assert all(item["namespace"] == "mcp__github" for item in items)


def test_two_tools_with_one_name_offer_the_first_and_name_the_second():
    clash = {"type": "namespace", "name": "other", "tools": [
        {"type": "function", "name": "shell", "parameters": {}}]}
    t = to_openai(codex_request(tools=[SHELL, clash]))
    assert [x["function"]["name"] for x in t.payload["tools"]] == ["shell"]
    assert t.dropped_tools == ["other/shell"]
    assert t.namespaces == {}


def test_reasoning_from_an_interrupted_turn_is_not_moved_to_a_later_one():
    t = to_openai({"model": "m", "input": [
        {"role": "user", "content": "q1"},
        {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "thinking about q1"}]},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "answer to q2"}]})
    assert t.payload["messages"] == [
        {"role": "user", "content": "q1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "answer to q2"}]


def test_tool_images_wait_until_the_parallel_results_are_all_in():
    t = to_openai({"model": "m", "input": [
        {"role": "user", "content": "look"},
        {"type": "function_call", "call_id": "a", "name": "view_image",
         "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "shell",
         "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": [
            {"type": "input_image", "image_url": "data:image/png;base64,AA"}]},
        {"type": "function_call_output", "call_id": "b", "output": "ok"}]})
    msgs = t.payload["messages"]
    assert [m["role"] for m in msgs] == [
        "user", "assistant", "tool", "tool", "user"]
    assert [c["id"] for c in msgs[1]["tool_calls"]] == ["a", "b"]
    assert msgs[4]["content"][0]["text"] == "Image returned by tool call a:"
