"""Phase 119, review round 7: regression tests for the runtime findings.

- conf3: argument text that is NOT valid JSON but held an early integer of
  more than 308 digits (or NaN, Infinity, 1e999) was refused for what it
  held, not as "not valid JSON": the parse hooks raised while the decoder
  was still scanning, before it reached the syntax error. The rule now:
  validity first. Text that is not JSON is "not valid JSON" whatever it
  holds; only valid JSON gets a "holds ..." reason or "not a JSON object".
  Text nested too deep for Python's decoder to read is the one case where
  validity cannot be told, and the reason says so.
- conf4: completion_tokens 0 for a non-empty reply was believed as exact,
  so the fit check before the next request left out the whole reply and a
  request was sent past the context window. 0 is now believed only for an
  empty reply (no content, no reasoning, no tool calls); for any other
  reply it is "not reported" and the reply is estimated and flagged.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import pytest

from app.gateway_middleware import estimate_tokens
from app.harness import context_engine as ce
from app.harness.mcp_client import load_mcp_config
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)


# == conf3: the reason follows JSON validity first ==========================================


DIGITS_309 = "1" * 309
DIGITS_5000 = "1" * 5000
DEEP_70 = "[" * 70 + "]" * 70                 # deeper than 64, readable by the decoder
TOO_DEEP_TO_READ = "[" * 5000                 # deeper than the decoder can read

NOT_JSON = "not JSON"
NOT_AN_OBJECT = "not an object"

# (argument text, what it must be called). The order of the reasons is the
# rule under test: validity, then what valid JSON holds (NaN or an
# infinity, then a long integer, then depth, as ce.unholdable orders them),
# then whether it is one object.
ARGUMENT_CASES = [
    # Not valid JSON, whatever it holds before the syntax error.
    ('{"n": ' + DIGITS_309 + ', "path": }', NOT_JSON),
    ('{"n": ' + DIGITS_5000 + ', "path": }', NOT_JSON),
    ('{"n": -' + DIGITS_309 + ', "path": }', NOT_JSON),
    ('{"n": NaN, "path": }', NOT_JSON),
    ('{"n": Infinity, "path": }', NOT_JSON),
    ('{"n": -Infinity, "path": }', NOT_JSON),
    ('{"n": 1e999, "path": }', NOT_JSON),
    ('{"n": ' + DIGITS_309, NOT_JSON),                     # cut off after the number
    ('{"n": NaN', NOT_JSON),
    ('{"n": ' + DEEP_70 + ', "path": }', NOT_JSON),
    ('[NaN, 1e999', NOT_JSON),
    ('{"path": "a.txt",}', NOT_JSON),
    # Valid JSON that holds a value no later step can keep exactly.
    ('{"path": "a.txt", "n": ' + DIGITS_309 + "}", ce.HUGE_INTEGER),
    ('{"path": "a.txt", "n": -' + DIGITS_5000 + "}", ce.HUGE_INTEGER),
    ('{"path": "a.txt", "n": NaN}', ce.NOT_FINITE),
    ('{"path": "a.txt", "n": -Infinity}', ce.NOT_FINITE),
    ('{"path": "a.txt", "n": 1e999}', ce.NOT_FINITE),
    ('{"path": "a.txt", "m": ' + DIGITS_309 + ', "n": NaN}', ce.NOT_FINITE),
    ('{"path": "a.txt", "n": NaN, "m": ' + DIGITS_309 + "}", ce.NOT_FINITE),
    ('{"path": "a.txt", "n": ' + DEEP_70 + "}", ce.TOO_DEEP),
    ('{"path": "a.txt", "n": ' + "[" * 70 + DIGITS_309 + "]" * 70 + "}", ce.HUGE_INTEGER),
    ('[NaN]', ce.NOT_FINITE),
    # Valid JSON, holdable, but not one object.
    ("[1, 2]", NOT_AN_OBJECT),
    ('"a.txt"', NOT_AN_OBJECT),
    ("null", NOT_AN_OBJECT),
    ("5", NOT_AN_OBJECT),
    ("true", NOT_AN_OBJECT),
    # Fine.
    ('{"path": "a.txt", "n": ' + "9" * 308 + "}", None),
]
ARGUMENT_IDS = [
    "309-digits-then-syntax-error", "5000-digits-then-syntax-error",
    "minus-309-then-syntax-error", "NaN-then-syntax-error", "Infinity-then-syntax-error",
    "minus-Infinity-then-syntax-error", "1e999-then-syntax-error", "cut-after-309-digits",
    "cut-after-NaN", "70-deep-then-syntax-error", "list-cut-after-NaN", "trailing-comma",
    "309-digits", "minus-5000-digits", "NaN", "minus-Infinity", "1e999",
    "309-digits-and-NaN", "NaN-and-309-digits", "70-deep", "309-digits-70-deep",
    "NaN-in-a-list", "list", "string", "null", "number", "true", "308-digits",
]


@pytest.mark.parametrize("text, expected", ARGUMENT_CASES, ids=ARGUMENT_IDS)
def test_conf3_the_parser_gives_validity_first(text, expected):
    if expected == NOT_JSON:
        with pytest.raises(ValueError) as raised:
            ce.loads_arguments(text)
        assert not isinstance(raised.value, ce.UnholdableArguments), str(raised.value)
        assert ce.arguments_refusal(text) is None
    elif expected == NOT_AN_OBJECT or expected is None:
        value = ce.loads_arguments(text)
        assert isinstance(value, dict) == (expected is None)
        assert ce.arguments_refusal(text) is None
    else:
        with pytest.raises(ce.UnholdableArguments) as raised:
            ce.loads_arguments(text)
        assert str(raised.value) == expected
        assert ce.arguments_refusal(text) == expected


EXAMPLE = '{"name": "<tool>", "arguments": {...}}'
DECLARED = {"read_file": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"]}}


INVALID_JSON = f"invalid JSON inside <tool_call>; expected {EXAMPLE}"
NOT_AN_OBJECT_BLOCK = f"the <tool_call> block is JSON but not an object; expected {EXAMPLE}"


def _block_reason(text: str, expected) -> str | None:
    """What fallback_repair_reason must say for `text` as a whole
    <tool_call> block. The gateway's own parser reads an object with a
    309-digit integer or 70 levels, and repairs a trailing comma: such a
    block is an object, and gets the next reason in line (it has no
    "name"). It cannot read NaN, 1e999 or more than 4,300 digits, so those
    blocks get the reason for what they hold."""
    if text == '{"path": "a.txt",}':
        return 'missing field "name"'
    if expected == NOT_JSON:
        return INVALID_JSON
    if expected == NOT_AN_OBJECT:
        return NOT_AN_OBJECT_BLOCK
    if expected == ce.NOT_FINITE or DIGITS_5000 in text:
        return f"the call holds {expected}"
    return 'missing field "name"'


@pytest.mark.parametrize("text, expected", ARGUMENT_CASES, ids=ARGUMENT_IDS)
def test_conf3_a_fallback_block_gives_validity_first(text, expected):
    """The same texts as a whole <tool_call> block (the fallback path reads
    the block, not the arguments alone)."""
    reason = ce.fallback_repair_reason("<tool_call>\n" + text + "\n</tool_call>", DECLARED)
    assert reason == _block_reason(text, expected)


INSIDE_A_BLOCK = [
    # arguments text, the reason for the whole block (None: the call is
    # recovered, and the run refuses it with the reason, as in native mode)
    ('{"path": "a.txt", "n": ' + DIGITS_309 + ', "x": }', INVALID_JSON),
    ('{"path": "a.txt", "n": NaN, "x": }', INVALID_JSON),
    ('{"path": "a.txt", "n": 1e999, "x": }', INVALID_JSON),
    ('{"path": "a.txt", "n": ' + DIGITS_5000 + ', "x": }', INVALID_JSON),
    ('{"path": "a.txt", "n": ' + DIGITS_309, INVALID_JSON),
    ('{"path": "a.txt", "n": NaN}', f"the call holds {ce.NOT_FINITE}"),
    ('{"path": "a.txt", "n": 1e999}', f"the call holds {ce.NOT_FINITE}"),
    ('{"path": "a.txt", "n": ' + DIGITS_5000 + "}", f"the call holds {ce.HUGE_INTEGER}"),
    ('{"path": "a.txt", "n": ' + DIGITS_309 + "}", None),
    ('["a.txt"]', '"arguments" must be a JSON object'),
]


@pytest.mark.parametrize("text, expected", INSIDE_A_BLOCK, ids=[
    "309-digits-then-syntax-error", "NaN-then-syntax-error", "1e999-then-syntax-error",
    "5000-digits-then-syntax-error", "cut-after-309-digits", "NaN", "1e999",
    "5000-digits", "309-digits", "list"])
def test_conf3_arguments_inside_a_block_give_validity_first(text, expected):
    inner = '{"name": "read_file", "arguments": ' + text + "}"
    reason = ce.fallback_repair_reason("<tool_call>\n" + inner + "\n</tool_call>", DECLARED)
    assert reason == expected


NATIVE_CASES = [
    ('{"start_line": ' + DIGITS_309 + ', "path": }', NOT_JSON),
    ('{"start_line": NaN, "path": }', NOT_JSON),
    ('{"start_line": 1e999, "path": }', NOT_JSON),
    ('{"path": "a.txt", "start_line": ' + DIGITS_309 + "}", ce.HUGE_INTEGER),
    ('{"path": "a.txt", "start_line": NaN}', ce.NOT_FINITE),
    ('{"path": "a.txt", "x": ' + DEEP_70 + "}", ce.TOO_DEEP),
    ("[1, 2]", NOT_AN_OBJECT),
    ('"a.txt"', NOT_AN_OBJECT),
    ("null", NOT_AN_OBJECT),
]


@pytest.mark.parametrize("text, expected", NATIVE_CASES, ids=[
    "309-digits-then-syntax-error", "NaN-then-syntax-error", "1e999-then-syntax-error",
    "309-digits", "NaN", "70-deep", "list", "string", "null"])
async def test_conf3_a_native_call_gives_validity_first(tmp_path, repo, runtimes,
                                                        text, expected):
    model = ScriptedModel([Reply(tool_calls=[call("read_file", text)]), Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    [result] = tool_turns(runtime, sid)
    content = result["content"]
    assert result["meta"]["ok"] is False
    if expected == NOT_JSON:
        assert content.startswith("Error: the arguments for read_file are not valid JSON"), content
    elif expected == NOT_AN_OBJECT:
        assert content.startswith(
            "Error: invalid arguments for read_file: they are JSON but not one JSON "
            "object."), content
        assert "not valid JSON" not in content
    else:
        assert content.startswith(
            f"Error: invalid arguments for read_file: they hold {expected}."), content
        assert "not valid JSON" not in content


@pytest.mark.parametrize("text", [
    TOO_DEEP_TO_READ + "]" * 5000,                         # valid JSON
    TOO_DEEP_TO_READ + "}",                                # not valid JSON
    '{"n": ' + TOO_DEEP_TO_READ + ', "path": }',           # not valid JSON
], ids=["valid", "invalid", "invalid-object"])
def test_conf3_text_too_deep_to_read_says_validity_is_not_known(text):
    """Python's decoder stops at about 1,000 levels. Past that, whether the
    rest is valid JSON is not known; the reason says so and claims neither
    "not valid JSON" nor that the text is JSON."""
    with pytest.raises(ce.UnholdableArguments) as raised:
        ce.loads_arguments(text)
    assert str(raised.value) == ce.TOO_DEEP_TO_READ
    assert "not known" in ce.TOO_DEEP_TO_READ
    assert ce.arguments_refusal(text) == ce.TOO_DEEP_TO_READ


# Same class in the MCP config reader (a file the admin writes).


@pytest.mark.parametrize("text", [
    '{"mcpServers": {}, "n": ' + DIGITS_5000 + ", }",
    '{"mcpServers": {}, "n": ' + DIGITS_5000,
], ids=["then-syntax-error", "cut-off"])
def test_conf3_an_mcp_config_that_is_not_json_is_invalid_json(text):
    """A number Python will not convert (more than 4,300 digits) used to be
    reported before the decoder reached the syntax error after it."""
    config = load_mcp_config(text, {})
    assert config.config_error.startswith("invalid JSON:"), config.config_error
    assert config.servers == ()


def test_conf3_an_mcp_config_with_a_long_number_still_says_so():
    config = load_mcp_config('{"mcpServers": {}, "n": ' + DIGITS_5000 + "}", {})
    assert config.config_error and "digits" in config.config_error
    assert not config.config_error.startswith("invalid JSON")


@pytest.mark.parametrize("text, valid", [
    ('{"mcpServers": {}, "n": ' + TOO_DEEP_TO_READ + "]" * 5000 + "}", True),
    ('{"mcpServers": {}, "n": ' + TOO_DEEP_TO_READ + "}", False),
], ids=["valid", "invalid"])
def test_conf3_an_mcp_config_too_deep_to_read_does_not_claim_invalid_json(text, valid):
    config = load_mcp_config(text, {})
    assert config.config_error and "nested too deeply" in config.config_error
    assert not config.config_error.startswith("invalid JSON"), config.config_error
    assert config.servers == ()


# == conf4: a completion count of 0 for a reply that is not empty ==========================


def test_conf4_completion_count_believes_zero_only_for_an_empty_reply():
    assert ce.completion_count(0, generated=False) == 0
    assert ce.completion_count(0, generated=True) is None
    assert ce.completion_count(7, generated=True) == 7
    assert ce.completion_count(7, generated=False) == 7
    for odd in (None, -1, True, 2 ** 63, "3", 1.0):
        assert ce.completion_count(odd, generated=True) is None
        assert ce.completion_count(odd, generated=False) is None


def _session(prompt: int) -> dict:
    return {"last_prompt_tokens": prompt, "last_call_epoch": 0, "prefix_epoch": 0,
            "system_prompt": "You are a coding agent.", "tools_json": "[]",
            "tool_mode": "native"}


def _turns(assistant: dict) -> list[dict]:
    return [{"step_index": 0, "role": "user", "content": "go", "meta": {}},
            {"step_index": 1, "role": "assistant", "meta": {}, "content": None,
             "reasoning_content": None, "tool_calls": None, **assistant}]


@pytest.mark.parametrize("assistant", [
    {"content": "lorem ipsum " * 3000},
    {"reasoning_content": "thinking " * 3000},
    {"tool_calls": [{"id": "c1", "name": "read_file",
                     "arguments": '{"path": "' + "a" * 30000 + '"}'}]},
], ids=["content", "reasoning", "tool-calls"])
def test_conf4_a_zero_completion_for_a_stored_reply_with_text_is_estimated(assistant):
    turns = _turns(assistant)
    tokens, exact = ce.context_tokens(_session(3000), turns, last_completion_tokens=0,
                                      last_call_through_step=0)
    assert exact is False
    assert tokens >= 3000 + ce.turn_tokens(turns[1]) - 50


def test_conf4_a_zero_completion_for_an_empty_stored_reply_is_still_believed():
    tokens, exact = ce.context_tokens(_session(3000), _turns({}), last_completion_tokens=0,
                                      last_call_through_step=0)
    assert (tokens, exact) == (3000, True)


BIG = "lorem ipsum dolor sit amet, consectetur adipiscing elit sed do " * 560   # ~35 KB


async def _completion_zero_run(tmp_path, repo, runtimes, *, reasoning: bool = False):
    """The finding's script: the server counts the prompt but sends
    completion_tokens 0 for a ~10k-token reply on a 12,000-token window."""
    (repo / "a.txt").write_text("hello\n")

    def first(payload):
        return Reply(content=None if reasoning else BIG, reasoning=BIG if reasoning else None,
                     tool_calls=[call("read_file", {"path": "a.txt"})],
                     usage={"prompt_tokens": estimate_tokens(payload), "completion_tokens": 0})

    def second(payload):
        return Reply(content="done", usage={"prompt_tokens": estimate_tokens(payload),
                                            "completion_tokens": 0})

    model = ScriptedModel([first, second])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(repo),
                                         "context_window": 12000,
                                         "max_output_tokens": 256}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    return runtime, model, sid, row


@pytest.mark.parametrize("reasoning", [False, True], ids=["content", "reasoning"])
async def test_conf4_a_zero_completion_never_sends_a_request_past_the_window(
        tmp_path, repo, runtimes, reasoning):
    runtime, model, sid, row = await _completion_zero_run(tmp_path, repo, runtimes,
                                                          reasoning=reasoning)
    sizes = [estimate_tokens(p) for p in model.payloads]
    assert all(size <= 12000 for size in sizes), sizes
    assert bool(row["tokens_estimated"]) is True
    # The reply was estimated: tokens_used holds far more than the prompts.
    assert row["tokens_used"] >= sum(sizes[:1]) + ce.estimate_tokens_text(BIG) - 50
    view = runtime.get(sid, role="admin")
    assert view["context"]["exact"] is False


async def test_conf4_a_zero_completion_for_an_empty_reply_is_still_exact(
        tmp_path, repo, runtimes):
    """Control: an empty reply really can cost 0 completion tokens."""
    model = ScriptedModel([Reply(content=None, usage={"prompt_tokens": 900,
                                                      "completion_tokens": 0})],
                          max_model_len=32768)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["tokens_used"], bool(row["tokens_estimated"])) == (900, False)


async def test_conf4_a_real_completion_count_is_still_believed(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="done", usage={"prompt_tokens": 900,
                                                        "completion_tokens": 7})],
                          max_model_len=32768)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["tokens_used"], bool(row["tokens_estimated"])) == (907, False)
    assert runtime.get(sid, role="admin")["context"]["exact"] is True


async def test_conf4_a_summarizer_that_reports_zero_completion_is_estimated(
        tmp_path, repo, runtimes):
    """The summarizer's reply is read from its whole message, whose reasoning
    fields the runtime does not read: its 0 is never believed."""
    model = ScriptedModel([Reply(content="done", usage={"prompt_tokens": 900,
                                                        "completion_tokens": 7})],
                          max_model_len=32768)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    await wait_run_end(runtime, sid)
    summary = "the summary " * 400
    response = {"choices": [{"message": {"role": "assistant", "content": summary}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 0}}
    runtime._account_summary(sid, {"messages": []}, response, summary)
    row = runtime.db.get_harness_session(sid)
    assert bool(row["tokens_estimated"]) is True
    assert row["tokens_used"] == 907 + 500 + ce.estimate_tokens_text(summary)
