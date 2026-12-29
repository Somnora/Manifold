"""The pure reliability layer of the /v1 gateway (Phase 116): think-tag
splitting, tool-call repair and its safety boundary, the canonical event
stream, and the OpenAI re-encoding. No app, no network."""

import json

import pytest

from app.gateway_middleware import (
    ChatStreamNormalizer,
    Finish,
    LeakedToolCallFilter,
    MiddlewareOptions,
    OpenAIStreamEncoder,
    ReasoningDelta,
    StreamError,
    StreamStart,
    TextDelta,
    ThinkSplitter,
    ToolCallEvent,
    UpstreamShapeError,
    Usage,
    apply_to_completion,
    collect_message,
    declared_tools,
    estimate_tokens,
    missing_required,
    name_empty_replies,
    normalize_completion,
    one_system_first,
    parse_leaked_call,
    repair_arguments,
    split_think,
    answer_only,
    sse_data,
    sse_event,
    strip_code_fence,
    strip_trailing_commas,
)

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"},
                                  "unit": {"type": "string"}},
                   "required": ["city"]}}}
NOARGS = {"type": "function", "function": {
    "name": "list_files", "parameters": {"type": "object", "properties": {}}}}
TOOLS = [WEATHER, NOARGS]
DECLARED = declared_tools(TOOLS)


def chunk(delta=None, *, finish=None, usage=None, stop_reason=None, **extra):
    body = {"id": "chatcmpl-1", "object": "chat.completion.chunk",
            "created": 1700000000, "model": "served"}
    body["choices"] = [] if delta is None and finish is None else [{
        "index": 0, "delta": delta or {}, "finish_reason": finish,
        **({"stop_reason": stop_reason} if stop_reason is not None else {})}]
    if usage is not None:
        body["usage"] = usage
    body.update(extra)
    return body


def run(chunks, options=None, *, done=True):
    """Feed chunks, return (events, normalizer)."""
    norm = ChatStreamNormalizer(options)
    events = []
    for c in chunks:
        events.extend(norm.feed_chunk(c))
    if done:
        norm.done = True
    events.extend(norm.finish())
    return events, norm


def text_of(events):
    return "".join(e.text for e in events if isinstance(e, TextDelta))


def reasoning_of(events):
    return "".join(e.text for e in events if isinstance(e, ReasoningDelta))


def calls_of(events):
    return [e.call for e in events if isinstance(e, ToolCallEvent)]


def options(**kw):
    kw.setdefault("declared_tools", DECLARED)
    kw.setdefault("id_seed", "req-1")
    return MiddlewareOptions(**kw)


# -- usage is the server's number or nothing ---------------------------------


def test_usage_reads_only_what_the_server_reported():
    usage = Usage.from_openai({
        "prompt_tokens": 120, "completion_tokens": 30,
        "prompt_tokens_details": {"cached_tokens": 100},
        "completion_tokens_details": {"reasoning_tokens": 12}})
    assert usage == Usage(120, 30, 100, 12)


@pytest.mark.parametrize("raw", [None, {}, "nope", {"prompt_tokens": None},
                                 {"prompt_tokens_details": None}])
def test_missing_usage_is_none_never_zero(raw):
    usage = Usage.from_openai(raw)
    assert usage.prompt_tokens is None
    assert usage.completion_tokens is None
    assert usage.cached_tokens is None


def test_a_reported_zero_is_a_real_zero_and_true_is_not_a_count():
    usage = Usage.from_openai({
        "prompt_tokens": True, "completion_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0}})
    assert usage.prompt_tokens is None        # bool is not a token count
    assert usage.completion_tokens == 0
    assert usage.cached_tokens == 0


# -- declared tools ------------------------------------------------------------


def test_declared_tools_maps_name_to_schema():
    assert set(DECLARED) == {"get_weather", "list_files"}
    assert DECLARED["get_weather"]["required"] == ["city"]
    assert declared_tools(None) == {}
    assert declared_tools([{"type": "web_search"}, "junk",
                           {"type": "function", "function": {}}]) == {}


# -- argument repair: syntax only ---------------------------------------------


def test_valid_arguments_are_returned_byte_for_byte():
    raw = '{"city":  "Paris"}'
    assert repair_arguments(raw) == ({"city": "Paris"}, raw, False)


@pytest.mark.parametrize("raw", [
    '```json\n{"city": "Paris"}\n```',
    '```\n{"city": "Paris"}\n```',
    '  ```JSON\n{"city": "Paris"}```  ',
    '{"city": "Paris",}',
    '{"city": "Paris" , }',
    '```json\n{"city": "Paris",}\n```',
    '"{\\"city\\": \\"Paris\\"}"',
    '{{"city": "Paris"}}',          # Qwen2.5-Coder's chat template shows calls so
    '{\n  {"city": "Paris"}\n}',
])
def test_syntactic_repairs(raw):
    parsed, text, repaired = repair_arguments(raw)
    assert parsed == {"city": "Paris"}
    assert json.loads(text) == {"city": "Paris"}
    assert repaired is True


def test_an_object_where_a_string_belongs_is_serialized():
    parsed, text, repaired = repair_arguments({"city": "Paris"})
    assert (parsed, json.loads(text), repaired) == (
        {"city": "Paris"}, {"city": "Paris"}, True)


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_no_arguments_is_the_empty_object(raw):
    assert repair_arguments(raw) == ({}, "{}", True)


@pytest.mark.parametrize("raw", [
    "{'city': 'Paris'}",            # single quotes: a guess, not attempted
    '{"city": "Par',                # truncated: never completed
    '{city: "Paris"}',              # unquoted key
    'Sure! {"city": "Paris"}',      # prose around it
    '{{"city": "Paris"}, {"city": "Rome"}}',        # which one?
    '["Paris"]',                    # not an object
    '"just a string"',
    "42",
])
def test_nothing_is_guessed(raw):
    parsed, text, repaired = repair_arguments(raw)
    assert parsed is None
    assert text == raw
    assert repaired is False


def test_trailing_commas_inside_strings_are_left_alone():
    raw = '{"note": "a, }", "list": [1, 2, ],}'
    assert json.loads(strip_trailing_commas(raw)) == {
        "note": "a, }", "list": [1, 2]}
    escaped = '{"q": "say \\"hi\\", ]"}'
    assert strip_trailing_commas(escaped) == escaped


def test_code_fence_must_be_the_whole_text():
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('Here: ```json\n{"a": 1}\n```') is None
    assert strip_code_fence('```a``` and ```b```') is None
    assert strip_code_fence("no fence") is None


def test_missing_required_names_the_gaps():
    schema = DECLARED["get_weather"]
    assert missing_required(schema, {"unit": "c"}) == ["city"]
    assert missing_required(schema, {"city": "x"}) == []
    assert missing_required({}, {}) == []
    assert missing_required(None, {}) == []


# -- leaked <tool_call> recovery: complete calls to declared tools only --------


def test_parse_leaked_call_accepts_a_complete_declared_call():
    inner = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    assert parse_leaked_call(inner, DECLARED) == (
        "get_weather", {"city": "Paris"})


@pytest.mark.parametrize("inner", [
    '{"name": "get_weather", "parameters": {"city": "Paris"}}',
    '{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}',
    '```json\n{"name": "get_weather", "arguments": {"city": "Paris",}}\n```',
    '{{"name": "get_weather", "arguments": {"city": "Paris"}}}',
])
def test_parse_leaked_call_tolerates_the_same_syntax_quirks(inner):
    assert parse_leaked_call(inner, DECLARED) == (
        "get_weather", {"city": "Paris"})


@pytest.mark.parametrize("inner", [
    '{"name": "delete_everything", "arguments": {}}',   # not declared
    '{"name": "get_weather", "arguments": {"unit": "c"}}',   # city missing
    '{"name": "get_weather"}',                          # required, absent
    '{"name": "get_weather", "arguments": ["Paris"]}',
    '{"arguments": {"city": "Paris"}}',
    '{"name": 7, "arguments": {}}',
    'get_weather(city="Paris")',
    '',
])
def test_parse_leaked_call_refuses_anything_less(inner):
    assert parse_leaked_call(inner, DECLARED) is None


def test_a_tool_with_no_required_fields_may_omit_arguments():
    assert parse_leaked_call('{"name": "list_files"}', DECLARED) == (
        "list_files", {})


def leak(text_pieces):
    f = LeakedToolCallFilter(DECLARED)
    out = []
    for piece in text_pieces:
        out.extend(f.feed(piece))
    out.extend(f.finish())
    return out


CALL = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'


def test_leak_filter_splits_text_and_call_and_trims_around_the_call():
    out = leak([f"Let me check.\n\n{CALL}\n"])
    assert out == [("text", "Let me check."),
                   ("call", ("get_weather", {"city": "Paris"}))]


def test_leak_filter_is_chunk_boundary_proof():
    whole = f"Checking\n{CALL}\n"
    expected = leak([whole])
    for size in (1, 2, 3, 5, 7, 11):
        pieces = [whole[i:i + size] for i in range(0, len(whole), size)]
        got = leak(pieces)
        text = "".join(v for k, v in got if k == "text")
        calls = [v for k, v in got if k == "call"]
        assert text == "".join(v for k, v in expected if k == "text")
        assert calls == [("get_weather", {"city": "Paris"})]


def test_a_refused_block_is_released_exactly_as_it_was():
    bad = '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>'
    text = f"before \n{bad}\n after"
    out = leak([text])
    assert [k for k, _ in out] == ["text"] * len(out)
    assert "".join(v for _, v in out) == text


def test_an_unclosed_block_is_text():
    text = 'thinking <tool_call>{"name": "get_weather", "argu'
    out = leak([text[:20], text[20:]])
    assert "".join(v for _, v in out) == text
    assert all(k == "text" for k, _ in out)


def test_plain_text_passes_through_whitespace_intact():
    text = "line one\n\n  line two  \n"
    for size in (1, 4, 100):
        pieces = [text[i:i + size] for i in range(0, len(text), size)]
        assert "".join(v for _, v in leak(pieces)) == text


def test_two_leaked_calls_in_one_reply():
    out = leak([CALL + "\n" + '<tool_call>{"name": "list_files"}</tool_call>'])
    assert out == [("call", ("get_weather", {"city": "Paris"})),
                   ("call", ("list_files", {}))]


# -- <think> splitting --------------------------------------------------------


def think(pieces):
    s = ThinkSplitter()
    out = []
    for piece in pieces:
        out.extend(s.feed(piece))
    out.extend(s.finish())
    reasoning = "".join(v for k, v in out if k == "reasoning")
    text = "".join(v for k, v in out if k == "text")
    return reasoning, text


def test_think_block_at_the_start_is_split():
    assert think(["<think>\nplan it\n</think>\n\nThe answer."]) == (
        "plan it", "The answer.")


def test_think_split_is_chunk_boundary_proof():
    whole = "  <think>step 1\nstep 2 </think>\n\nDone: 42 <think> not a tag"
    for size in (1, 2, 3, 4, 6, 9, 200):
        pieces = [whole[i:i + size] for i in range(0, len(whole), size)]
        assert think(pieces) == ("step 1\nstep 2",
                                 "Done: 42 <think> not a tag")


def test_reasoning_streams_before_the_block_closes():
    s = ThinkSplitter()
    assert s.feed("<think>first part ") == [("reasoning", "first part")]
    assert s.feed("second") == [("reasoning", " second")]
    assert s.feed("</think>ok") == [("text", "ok")]


def test_text_without_a_leading_think_is_untouched():
    for text in ["plain answer", "  indented", "a <think>b</think> c",
                 "</think> orphan", "<thinking>not the tag</thinking>", "<"]:
        assert think([text]) == ("", text)
        assert split_think(text) == (None, text)


def test_unterminated_think_is_all_reasoning():
    assert think(["<think>cut off mid"]) == ("cut off mid", "")
    assert split_think("<think>cut off mid") == ("cut off mid", None)


def test_split_think_whole_message():
    assert split_think("<think>why</think>because") == ("why", "because")
    assert split_think("<think></think>only answer") == (None, "only answer")


@pytest.mark.parametrize("content, answer", [
    ("because", "because"), ("", ""),
    ("<think>why</think>\nbecause", "because"),
    ("<think></think>because", "because"),
    ("why</think>\n\nbecause", "because"),      # the opening tag stood in the prompt
    ("<think>cut off", ""), ("<think></think>", ""),
    # Its thought is over: what it then says about tags stays.
    ("<think>why</think>It ends with </think>, always.", "It ends with </think>, always."),
])
def test_an_answer_without_its_thought(content, answer):
    assert answer_only(content) == answer


# -- the normalizer: text and reasoning ----------------------------------------


def test_plain_text_stream():
    events, norm = run([chunk({"role": "assistant", "content": "Hel"}),
                        chunk({"content": "lo"}),
                        chunk({}, finish="stop")])
    assert isinstance(events[0], StreamStart)
    assert events[0] == StreamStart("chatcmpl-1", "served", 1700000000)
    assert text_of(events) == "Hello"
    assert events[-1] == Finish("stop", None, Usage(), None)
    assert norm.first_token and norm.repairs == 0 and norm.tool_calls == 0


def test_upstream_reasoning_content_passes_through():
    events, _ = run([chunk({"reasoning_content": "hmm"}),
                     chunk({"content": "<think>literal</think>"}),
                     chunk({}, finish="stop")])
    assert reasoning_of(events) == "hmm"
    # The server already splits reasoning: its content is not re-split.
    assert text_of(events) == "<think>literal</think>"


def test_newer_vllm_reasoning_field_is_read_too():
    events, _ = run([chunk({"reasoning": "hmm"}), chunk({}, finish="stop")])
    assert reasoning_of(events) == "hmm"


def test_inline_think_is_split_when_the_server_did_not():
    events, _ = run([chunk({"content": "<think>pl"}), chunk({"content": "an</th"}),
                     chunk({"content": "ink>\n\nans"}), chunk({"content": "wer"}),
                     chunk({}, finish="stop")])
    assert reasoning_of(events) == "plan"
    assert text_of(events) == "answer"


def test_raw_mode_changes_nothing():
    raw = MiddlewareOptions.raw()
    content = f"<think>x</think>y\n{CALL}"
    events, norm = run([chunk({"content": content}), chunk({}, finish="stop")],
                       raw)
    assert text_of(events) == content
    assert reasoning_of(events) == "" and calls_of(events) == []
    assert norm.repairs == 0


def test_stop_sequence_is_reported_only_when_the_server_names_it():
    events, _ = run([chunk({"content": "a"}),
                     chunk({}, finish="stop", stop_reason="###")])
    assert events[-1].stop_sequence == "###"
    events, _ = run([chunk({"content": "a"}),
                     chunk({}, finish="stop", stop_reason=151645)])
    assert events[-1].stop_sequence is None      # a token id is not a string
    events, _ = run([chunk({"content": "a"}),
                     chunk({}, finish="length", stop_reason="###")])
    assert events[-1].stop_sequence is None


def test_usage_chunk_is_carried_on_finish():
    usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
             "prompt_tokens_details": {"cached_tokens": 8}}
    events, _ = run([chunk({"content": "a"}), chunk({}, finish="stop"),
                     chunk(usage=usage)])
    assert events[-1].usage == Usage(10, 3, 8, None)
    assert events[-1].raw_usage == usage


def test_no_usage_from_the_server_is_no_usage():
    events, _ = run([chunk({"content": "a"}), chunk({}, finish="stop")])
    assert events[-1].usage == Usage()
    assert events[-1].raw_usage is None


def test_done_without_a_finish_reason_is_a_clean_end():
    events, _ = run([chunk({"content": "a"})], done=True)
    assert events[-1] == Finish(None, None, Usage(), None)


def test_a_cut_stream_is_an_error_not_a_finished_turn():
    events, _ = run([chunk({"content": "half a rep"})], done=False)
    assert text_of(events) == "half a rep"
    assert isinstance(events[-1], StreamError)
    assert not any(isinstance(e, Finish) for e in events)


@pytest.mark.parametrize("body", [
    {"error": {"message": "CUDA out of memory", "type": "server_error"}},
    {"error": "CUDA out of memory"},
    {"object": "error", "message": "CUDA out of memory", "code": 500},
])
def test_upstream_error_event(body):
    norm = ChatStreamNormalizer()
    events = norm.feed_chunk(chunk({"content": "a"}))
    events += norm.feed_chunk(body)
    assert events[-1] == StreamError("CUDA out of memory")
    # Nothing follows an error: no Finish, no second error.
    assert norm.feed_chunk(chunk({"content": "b"})) == []
    assert norm.finish() == []


def test_feed_sse_handles_done_comments_and_junk():
    norm = ChatStreamNormalizer()
    assert norm.feed_sse(": keep-alive\n\n") == []
    assert norm.feed_sse("data: not json\n\n") == []
    events = norm.feed_sse("data: " + json.dumps(chunk({"content": "hi"}))
                           + "\n\n")
    assert text_of(events) == "hi"
    assert norm.feed_sse("data: [DONE]\n\n") == [] and norm.done is True
    assert isinstance(norm.finish()[-1], Finish)


# -- the normalizer: tool calls -------------------------------------------------


def tool_delta(index, *, id=None, name=None, arguments=None):
    fn = {}
    if name is not None:
        fn["name"] = name
    if arguments is not None:
        fn["arguments"] = arguments
    call = {"index": index, "function": fn}
    if id is not None:
        call["id"] = id
        call["type"] = "function"
    return {"tool_calls": [call]}


def test_streamed_tool_call_is_emitted_whole():
    events, norm = run([
        chunk(tool_delta(0, id="call_a", name="get_weather", arguments="")),
        chunk(tool_delta(0, arguments='{"ci')),
        chunk(tool_delta(0, arguments='ty": "Paris"}')),
        chunk({}, finish="tool_calls"),
    ], options())
    [call] = calls_of(events)
    assert (call.index, call.id, call.name) == (0, "call_a", "get_weather")
    assert call.arguments == '{"city": "Paris"}'      # the model's own bytes
    assert call.parsed == {"city": "Paris"} and not call.repaired
    assert events[-1].finish_reason == "tool_calls"
    assert norm.tool_calls == 1 and norm.repairs == 0


def test_parallel_and_interleaved_tool_calls_come_out_in_order():
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather", arguments='{"city":')),
        chunk(tool_delta(1, id="b", name="list_files", arguments="{")),
        chunk(tool_delta(0, arguments=' "Paris"}')),
        chunk(tool_delta(1, arguments="}")),
        chunk({}, finish="tool_calls"),
    ], options())
    calls = calls_of(events)
    assert [(c.index, c.id, c.name, c.parsed) for c in calls] == [
        (0, "a", "get_weather", {"city": "Paris"}),
        (1, "b", "list_files", {})]


@pytest.mark.parametrize("arguments", [
    '```json\n{"city": "Paris"}\n```', '{"city": "Paris",}'])
def test_malformed_arguments_are_repaired_and_counted(arguments):
    events, norm = run([
        chunk(tool_delta(0, id="a", name="get_weather", arguments=arguments)),
        chunk({}, finish="tool_calls")], options())
    [call] = calls_of(events)
    assert call.parsed == {"city": "Paris"} and call.repaired
    assert json.loads(call.arguments) == {"city": "Paris"}
    assert norm.repairs == 1


def test_unrepairable_arguments_are_passed_on_unparsed_never_invented():
    events, norm = run([
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"city": "Par')),
        chunk({}, finish="tool_calls")], options())
    [call] = calls_of(events)
    assert call.parsed is None
    assert call.arguments == '{"city": "Par'
    assert not call.repaired and norm.repairs == 0


def test_repair_never_adds_a_missing_required_field():
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"unit": "c",}')),
        chunk({}, finish="tool_calls")], options())
    [call] = calls_of(events)
    assert call.parsed == {"unit": "c"}          # city is still missing


def test_missing_tool_call_id_is_derived_from_the_seed():
    def ids(seed):
        events, _ = run([
            chunk(tool_delta(0, name="list_files", arguments="{}")),
            chunk({}, finish="tool_calls")], options(id_seed=seed))
        return [c.id for c in calls_of(events)]
    assert ids("req-1") == ids("req-1")
    assert ids("req-1") != ids("req-2")
    assert ids("req-1")[0].startswith("call_")


def test_unindexed_whole_calls_are_separate_calls():
    """Ollama-style: each call arrives complete, with no index."""
    def whole(name, args):
        return {"tool_calls": [{"id": f"c-{name}", "type": "function",
                                "function": {"name": name, "arguments": args}}]}
    events, _ = run([chunk(whole("get_weather", {"city": "Paris"})),
                     chunk(whole("list_files", "{}")),
                     chunk({}, finish="tool_calls")], options())
    calls = calls_of(events)
    assert [c.name for c in calls] == ["get_weather", "list_files"]
    assert calls[0].parsed == {"city": "Paris"} and calls[0].repaired


def test_a_repeated_function_name_is_not_doubled():
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather", arguments='{"city"')),
        chunk(tool_delta(0, name="get_weather", arguments=': "Paris"}')),
        chunk({}, finish="tool_calls")], options())
    assert calls_of(events)[0].name == "get_weather"


def test_leaked_call_in_content_becomes_a_tool_call():
    pieces = ["I will look.\n", CALL[:25], CALL[25:], "\n"]
    events, norm = run([chunk({"content": p}) for p in pieces]
                       + [chunk({}, finish="stop")], options())
    assert text_of(events) == "I will look."
    [call] = calls_of(events)
    assert call.name == "get_weather" and call.parsed == {"city": "Paris"}
    assert call.leaked and call.repaired
    # The server said "stop" because its parser missed the call.
    assert events[-1].finish_reason == "tool_calls"
    assert norm.repairs == 1 and norm.tool_calls == 1


def test_leak_recovery_needs_declared_tools_and_permission():
    stream = [chunk({"content": CALL}), chunk({}, finish="stop")]
    for opts in (MiddlewareOptions(),                       # none declared
                 options(tools_allowed=False),              # tool_choice none
                 options(repair_tools=False)):
        events, norm = run(stream, opts)
        assert text_of(events) == CALL
        assert calls_of(events) == [] and norm.repairs == 0
        assert events[-1].finish_reason == "stop"


def test_think_then_leaked_call():
    content = f"<think>need weather</think>\n{CALL}"
    events, _ = run([chunk({"content": content}), chunk({}, finish="stop")],
                    options())
    assert reasoning_of(events) == "need weather"
    assert text_of(events) == ""
    assert [c.name for c in calls_of(events)] == ["get_weather"]


def test_length_finish_is_not_rewritten_to_tool_calls():
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather", arguments='{"ci')),
        chunk({}, finish="length")], options())
    assert events[-1].finish_reason == "length"
    # The limit fell inside the call: it was never finished, so it is not
    # handed to anyone (a client dispatches whatever call it is given).
    assert calls_of(events) == []


def test_for_chat_payload_reads_tools_and_tool_choice():
    opts = MiddlewareOptions.for_chat_payload(
        {"tools": TOOLS, "tool_choice": "none"}, id_seed="s")
    assert set(opts.declared_tools) == {"get_weather", "list_files"}
    assert opts.tools_allowed is False and opts.id_seed == "s"
    raw = MiddlewareOptions.for_chat_payload({"tools": TOOLS}, raw=True)
    assert not raw.split_think and not raw.repair_tools
    assert raw.declared_tools == {}


# -- whole completions run the same machines ------------------------------------


def completion(message, *, finish="stop", usage=None, **choice_extra):
    body = {"id": "chatcmpl-9", "object": "chat.completion",
            "created": 1700000001, "model": "served",
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish, **choice_extra}]}
    if usage is not None:
        body["usage"] = usage
    return body


def test_normalize_completion_matches_the_stream():
    content = f"<think>why</think>Sure.\n{CALL}"
    whole = normalize_completion(
        completion({"role": "assistant", "content": content}), options())
    events, _ = run([chunk({"content": content[i:i + 5]})
                     for i in range(0, len(content), 5)]
                    + [chunk({}, finish="stop")], options())
    streamed = collect_message(events)
    assert whole.reasoning == streamed.reasoning == "why"
    assert whole.content == streamed.content == "Sure."
    assert [c.parsed for c in whole.tool_calls] == [{"city": "Paris"}]
    assert whole.finish_reason == streamed.finish_reason == "tool_calls"
    assert whole.repairs == 1


def test_normalize_completion_structured_calls_and_usage():
    msg = normalize_completion(completion(
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city": "Paris",}'}},
            {"id": "b", "type": "function", "function": {
                "name": "list_files", "arguments": "{}"}}]},
        finish="tool_calls",
        usage={"prompt_tokens": 50, "completion_tokens": 9}), options())
    assert msg.content is None and msg.reasoning is None
    assert [(c.id, c.repaired) for c in msg.tool_calls] == [
        ("a", True), ("b", False)]
    assert msg.usage == Usage(50, 9, None, None)
    assert (msg.upstream_id, msg.model, msg.created) == (
        "chatcmpl-9", "served", 1700000001)
    assert msg.repairs == 1


@pytest.mark.parametrize("body", [None, {}, {"choices": []},
                                  {"choices": ["x"]}, {"error": "boom"},
                                  {"choices": [{"message": {}}],
                                   "error": {"message": "boom"}}])
def test_normalize_completion_refuses_a_body_that_is_not_one(body):
    with pytest.raises(UpstreamShapeError):
        normalize_completion(body)


def test_apply_to_completion_touches_only_the_message():
    upstream = completion(
        {"role": "assistant", "content": f"<think>t</think>hi\n{CALL}"},
        usage={"prompt_tokens": 1, "completion_tokens": 2},
        logprobs=None)
    upstream["system_fingerprint"] = "fp"
    msg = normalize_completion(upstream, options())
    out = apply_to_completion(upstream, msg)
    assert out["id"] == "chatcmpl-9" and out["system_fingerprint"] == "fp"
    assert out["usage"] == upstream["usage"]
    choice = out["choices"][0]
    assert choice["message"]["content"] == "hi"
    assert choice["message"]["reasoning_content"] == "t"
    assert choice["message"]["tool_calls"][0]["function"] == {
        "name": "get_weather", "arguments": '{"city": "Paris"}'}
    assert choice["finish_reason"] == "tool_calls"
    # The upstream object was not mutated.
    assert upstream["choices"][0]["message"]["content"].startswith("<think>")


def test_apply_to_completion_is_identity_for_a_clean_reply():
    upstream = completion({"role": "assistant", "content": "plain"})
    out = apply_to_completion(upstream, normalize_completion(upstream))
    assert out == upstream


# -- OpenAI re-encoding -----------------------------------------------------------


def encode(events, **kw):
    enc = OpenAIStreamEncoder(fallback_id="chatcmpl-x", fallback_model="m",
                              **kw)
    out = []
    for e in events:
        out.extend(enc.feed(e))
    return out


def test_every_encoded_chunk_is_one_well_formed_sse_event():
    events, _ = run([chunk({"content": "<think>a</think>b"}),
                     chunk(tool_delta(0, id="c", name="list_files",
                                      arguments="{}")),
                     chunk({}, finish="tool_calls")], options())
    out = encode(events)
    for item in out:
        assert item.startswith("data: ") and item.endswith("\n\n")
        assert item.count("\n\n") == 1
    assert out[-1] == "data: [DONE]\n\n"
    bodies = [json.loads(sse_data(i)) for i in out[:-1]]
    assert all(b["id"] == "chatcmpl-1" and b["model"] == "served"
               and b["created"] == 1700000000 for b in bodies)
    deltas = [b["choices"][0]["delta"] for b in bodies]
    assert deltas[0] == {"role": "assistant", "reasoning_content": "a"}
    assert deltas[1] == {"content": "b"}
    assert deltas[2]["tool_calls"][0] == {
        "index": 0, "id": "c", "type": "function",
        "function": {"name": "list_files", "arguments": "{}"}}
    assert bodies[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert bodies[-1]["choices"][0]["delta"] == {}


def test_encoder_mirrors_a_stream_that_gave_no_finish_reason():
    events, _ = run([chunk({"content": "a"}), chunk({"content": "b"})])
    out = encode(events)
    assert len(out) == 3 and out[-1] == "data: [DONE]\n\n"
    assert all("content" in json.loads(sse_data(i))["choices"][0]["delta"]
               for i in out[:-1])


def test_usage_chunk_only_when_asked_and_only_when_reported():
    usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
    with_usage, _ = run([chunk({"content": "a"}), chunk({}, finish="stop"),
                         chunk(usage=usage)])
    without, _ = run([chunk({"content": "a"}), chunk({}, finish="stop")])

    def usage_chunks(events, **kw):
        return [json.loads(sse_data(i)) for i in encode(events, **kw)[:-1]
                if "usage" in json.loads(sse_data(i))]
    assert usage_chunks(with_usage) == []
    [u] = usage_chunks(with_usage, include_usage=True)
    assert u["usage"] == usage and u["choices"] == []
    assert usage_chunks(without, include_usage=True) == []


def test_encoder_reports_a_stream_error_in_the_openai_envelope():
    [out] = encode([StreamError("boom")])
    assert json.loads(sse_data(out)) == {
        "error": {"message": "boom", "type": "api_error"}}


# -- SSE helpers and the estimate ----------------------------------------------


def test_sse_helpers_round_trip():
    event = sse_event({"a": "é"}, event="ping")
    assert event == 'event: ping\ndata: {"a":"é"}\n\n'
    assert json.loads(sse_data(event)) == {"a": "é"}
    assert sse_data(": comment\n\n") is None
    assert sse_data("data: one\ndata: two\n\n") == "one\ntwo"
    assert sse_data("data:tight\n\n") == "tight"


def test_estimate_is_deterministic_and_grows_with_input():
    small = {"messages": [{"role": "user", "content": "hello"}]}
    big = {"messages": [{"role": "system", "content": "x" * 7000},
                        {"role": "user", "content": [
                            {"type": "text", "text": "hello"},
                            {"type": "image_url", "image_url": {"url": "u"}}]},
                        {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "a", "type": "function", "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}'}}]}],
           "tools": TOOLS}
    assert estimate_tokens(small) == estimate_tokens(small) == 6
    assert estimate_tokens(big) > 2000
    assert estimate_tokens({}) == 0
    assert estimate_tokens({"messages": ["junk", None]}) == 0


def test_sglang_matched_stop_names_the_stop_sequence():
    body = {"id": "c", "model": "m", "choices": [{
        "index": 0, "message": {"role": "assistant", "content": "x"},
        "finish_reason": "stop", "matched_stop": "</done>"}]}
    assert normalize_completion(body).stop_sequence == "</done>"
    body["choices"][0]["matched_stop"] = 151645        # an EOS token id
    assert normalize_completion(body).stop_sequence is None


# -- a quoted <tool_call> is not a call (Phase 116 review) ---------------------------


QUOTED = [
    # In a fenced code block, with prose after it.
    'I would emit something like this:\n\n```\n' + CALL + '\n```\n\n'
    'But I will NOT run that.',
    # In a fenced block that ends the reply.
    'The format:\n```xml\n' + CALL + '\n```',
    '~~~\n' + CALL + '\n~~~\n',
    # Inline, in backticks or bare, mid-sentence or ending the reply.
    'The format is `' + CALL + '` - never emit it without asking.',
    'The format is ' + CALL,
    'Call it like so: ' + CALL + '\n',
    # On its own line, but the model kept talking: it was an example.
    'For example:\n' + CALL + '\nwould fetch the weather. Shall I?',
    # Inside a think block that is not at the start of the reply.
    'Hmm. <think>\n' + CALL + '\n</think> No, I should ask first.',
    # An echoed file with one call followed by more content.
    'The log says:\n' + CALL + '\n' + CALL + '\nEND OF LOG',
]


@pytest.mark.parametrize("text", QUOTED)
def test_a_quoted_tool_call_is_never_executed(text):
    for size in (len(text), 1, 3, 7):
        pieces = [text[i:i + size] for i in range(0, len(text), size)]
        got = leak(pieces)
        assert [k for k, _ in got if k == "call"] == [], (size, got)
        # And the text comes back exactly as the model wrote it.
        assert "".join(v for k, v in got if k == "text") == text.rstrip() \
            or "".join(v for k, v in got if k == "text") == text
    msg = normalize_completion(completion(
        {"role": "assistant", "content": text}), options())
    assert msg.tool_calls == [] and msg.finish_reason == "stop"
    assert msg.repairs == 0


def test_real_leaked_calls_at_the_end_of_the_reply_are_still_recovered():
    for text in (CALL, "\n" + CALL + "\n", "Let me check.\n" + CALL,
                 "Let me check.\n\n" + CALL + "\n" + CALL + "\n\n",
                 "  " + CALL):
        got = leak([text])
        assert [v for k, v in got if k == "call"] == [
            ("get_weather", {"city": "Paris"})] * text.count("<tool_call>")
    # A fence that was opened AND closed earlier does not hide a real call.
    text = "Here is the plan:\n```\nstep 1\n```\nNow doing it.\n" + CALL
    got = leak([text])
    assert [v for k, v in got if k == "call"] == [
        ("get_weather", {"city": "Paris"})]


def test_nan_and_infinity_are_not_json():
    for raw in ('{"city": "Paris", "days": NaN}', '{"days": Infinity}',
                '{"days": -Infinity}', '{"days": NaN,}'):
        parsed, text, repaired = repair_arguments(raw)
        assert parsed is None and text == raw and repaired is False


def test_empty_arguments_are_not_read_as_an_object_a_required_field_is_missing():
    # get_weather requires "city": "" is an unfinished call, not {}.
    events, norm = run([
        chunk(tool_delta(0, id="a", name="get_weather", arguments="")),
        chunk({}, finish="tool_calls")], options())
    call = calls_of(events)[0]
    assert call.parsed is None and call.arguments == ""
    assert norm.repairs == 0
    # A tool with no required fields really can be called with nothing.
    events, _ = run([
        chunk(tool_delta(0, id="a", name="list_files", arguments="")),
        chunk({}, finish="tool_calls")], options())
    assert calls_of(events)[0].parsed == {}


def test_a_cut_stream_hands_out_no_half_finished_call():
    events, norm = run([
        chunk({"content": "Working."}),
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"city": "Par'))], options(), done=False)
    assert calls_of(events) == []
    assert isinstance(events[-1], StreamError)
    assert norm.dropped_calls == 1
    # Even a call that LOOKS whole is not handed out: the turn never ended.
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"city": "Paris"}'))], options(),
        done=False)
    assert calls_of(events) == [] and isinstance(events[-1], StreamError)


def test_truncation_keeps_whole_calls_and_drops_the_cut_one():
    events, norm = run([
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"city": "Paris"}')),
        chunk(tool_delta(1, id="b", name="get_weather", arguments='{"ci')),
        chunk({}, finish="length")], options())
    assert [c.id for c in calls_of(events)] == ["a"]
    assert events[-1].finish_reason == "length" and norm.dropped_calls == 1
    # A leaked call in a truncated reply did not "end" the reply.
    events, _ = run([chunk({"content": "ok\n" + CALL}),
                     chunk({}, finish="length")], options())
    assert calls_of(events) == []


def test_two_calls_numbered_the_same_stay_two_calls():
    events, _ = run([
        chunk(tool_delta(0, id="a", name="get_weather",
                         arguments='{"city": "Paris"}')),
        chunk(tool_delta(0, id="b", name="list_files",
                         arguments='{"path": "."}')),
        chunk({}, finish="tool_calls")], options())
    calls = calls_of(events)
    assert [(c.id, c.name, c.parsed) for c in calls] == [
        ("a", "get_weather", {"city": "Paris"}),
        ("b", "list_files", {"path": "."})]


def test_an_empty_reply_stays_the_empty_string():
    upstream = completion({"role": "assistant", "content": ""})
    out = apply_to_completion(upstream, normalize_completion(upstream,
                                                             options()))
    assert out["choices"][0]["message"]["content"] == ""


# -- one system message, and that one first (Phase 387) -------------------------

def said(role, content, **more):
    return {"role": role, "content": content, **more}


BASE = said("system", "You are an agent.")
NOTE = "<system_message>\nBe quick.\n</system_message>"
CALLS = said("assistant", None, tool_calls=[
    {"id": f"c{i}", "type": "function",
     "function": {"name": "list_files", "arguments": "{}"}} for i in (1, 2)])
FIRST, SECOND = (said("tool", f"r{i}", tool_call_id=f"c{i}") for i in (1, 2))


@pytest.mark.parametrize("before, after", [
    # Behind the user's words, and in front of the next ones.
    ([BASE, said("user", "a"), said("system", "Be quick.")],
     [BASE, said("user", f"a\n\n{NOTE}")]),
    ([BASE, said("user", "a"), said("assistant", "b"), said("system", "Be quick."),
      said("user", "c")],
     [BASE, said("user", "a"), said("assistant", "b"), said("user", f"{NOTE}\n\nc")]),
    # The answers to a tool call stay together, right behind it.
    ([BASE, CALLS, FIRST, said("system", "Be quick."), SECOND],
     [BASE, CALLS, FIRST, SECOND, said("user", NOTE)]),
    ([BASE, CALLS, FIRST, SECOND, said("developer", "Be quick."), said("assistant", "b")],
     [BASE, CALLS, FIRST, SECOND, said("user", NOTE), said("assistant", "b")]),
    # A message made of parts keeps them: there may be a picture among them.
    ([said("user", [{"type": "image_url", "image_url": {"url": "u"}}]),
      said("system", [{"type": "text", "text": "Be quick."}])],
     [said("user", [{"type": "image_url", "image_url": {"url": "u"}},
                    {"type": "text", "text": NOTE}])]),
    # Those that open the conversation become one.
    ([BASE, said("developer", "Be quick."), said("user", "a")],
     [said("system", "You are an agent.\n\nBe quick."), said("user", "a")]),
    ([said("developer", "Be quick."), said("user", "a")],
     [said("system", "Be quick."), said("user", "a")]),
    # An empty one says nothing.
    ([BASE, said("user", "a"), said("system", "")], [BASE, said("user", "a")]),
])
def test_a_later_system_message_becomes_part_of_the_users_turn(before, after):
    copy = json.loads(json.dumps(before))
    assert one_system_first(before) == after
    assert before == copy                       # the caller's list is not touched


@pytest.mark.parametrize("messages", [
    [], [said("user", "a")], [BASE, said("user", "a"), CALLS, FIRST, SECOND],
    # What is no conversation goes on as it is: the model server says what is wrong.
    None, "hello", [BASE, "hello"], [said("system", 5), said("user", "a")],
])
def test_a_conversation_without_a_later_system_message_is_not_changed(messages):
    assert one_system_first(messages) == messages


def test_the_next_request_begins_with_what_the_server_has_cached():
    """A model server keeps what it has read. It helps only when the next request
    of the conversation begins with the same messages."""
    talk = [BASE, said("user", "a"), said("system", "Be quick."), CALLS, FIRST, SECOND,
            said("system", "Be quick."), said("assistant", "b"), said("user", "c"),
            said("assistant", "d")]
    whole = one_system_first(talk)
    for end in (3, 7, 9):                       # where it is the model's turn
        part = one_system_first(talk[:end])
        assert whole[:len(part)] == part


@pytest.mark.parametrize("empty", ["", None, []])
def test_an_earlier_reply_with_nothing_in_it_gets_words(empty):
    """Ministral 3 refuses every request that has an empty reply in it."""
    thought = said("assistant", empty, reasoning_content="Hm.")
    assert name_empty_replies([BASE, said("user", "a"), thought, said("user", "b")]) == [
        BASE, said("user", "a"), {**thought, "content": "(no answer)"}, said("user", "b")]
    # A reply that calls a tool is not empty, and the last one may be continued.
    for untouched in ([CALLS, FIRST, SECOND], [said("user", "a"), said("assistant", empty)],
                      [], None, ["hello", said("user", "a")]):
        assert name_empty_replies(untouched) == untouched
