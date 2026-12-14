"""Phase 119, review round 8: regression tests for the runtime finding.

- conf2: a fallback-mode <tool_call> block was judged after str.strip().
  str.strip() removes every Unicode whitespace character (a no-break space,
  a form feed, U+2028, U+3000 ...), but JSON allows only four: space, tab,
  CR and LF. So text that is NOT JSON was judged as if it were: a valid
  call after a no-break space got "not a valid tool call", an object
  holding NaN after one got "the call holds NaN ...", and a list after one
  got "JSON but not an object". The block is now parsed exactly as written,
  the same text native mode parses, so both modes give the same reason.

- Same class: the "text after the call" check used str.strip() too. The
  gateway's leaked-call filter lets only space, tab, CR and LF follow a
  recovered call; anything else (a no-break space) is text, and the calls
  are given back as text. The check called that reply fine, so the model
  was told nothing and the run ended on a reply holding an unrun call.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import pytest

from app import gateway_middleware
from app.gateway_middleware import LeakedToolCallFilter
from app.harness import context_engine as ce
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)


EXAMPLE = '{"name": "<tool>", "arguments": {...}}'
DECLARED = {"read_file": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"]}}
INVALID_JSON = f"invalid JSON inside <tool_call>; expected {EXAMPLE}"
NOT_AN_OBJECT_BLOCK = f"the <tool_call> block is JSON but not an object; expected {EXAMPLE}"
TEXT_AFTER = ("text after the call: a reply that calls tools must end with its "
              "<tool_call> blocks, with nothing written after them")

GOOD_CALL = '{"name": "read_file", "arguments": {"path": "README.md"}}'
GOOD_BLOCK = "<tool_call>" + GOOD_CALL + "</tool_call>"

# Whitespace to Python's str.strip() that JSON does not allow.
NOT_JSON_WHITESPACE = {
    "no-break-space": " ", "form-feed": "\x0c", "vertical-tab": "\x0b",
    "next-line": "\x85", "line-separator": " ", "ideographic-space": "　",
}
JSON_WHITESPACE = {"space": " ", "tab": "\t", "cr": "\r", "lf": "\n"}


def _block(inner: str) -> str:
    return "<tool_call>" + inner + "</tool_call>"


def _gateway_calls(text: str) -> list:
    """The calls the gateway's leaked-call filter recovers from a reply."""
    leaked = LeakedToolCallFilter(DECLARED)
    out = leaked.feed(text) + leaked.finish()
    return [item for item in out if item[0] == "call"]


# == conf2: a block is judged as written, validity first =====================================


@pytest.mark.parametrize("where", ["before", "after"])
@pytest.mark.parametrize("char", NOT_JSON_WHITESPACE.values(), ids=NOT_JSON_WHITESPACE.keys())
@pytest.mark.parametrize("body", [
    GOOD_CALL,
    '{"name": "read_file", "arguments": {"path": "README.md", "n": NaN}}',
    '{"name": "read_file", "arguments": {"path": "README.md", "n": 1e999}}',
    "[1, 2]",
    '"read_file"',
], ids=["valid-call", "NaN", "1e999", "list", "string"])
def test_conf2_non_json_whitespace_in_a_block_is_invalid_json(body, char, where):
    inner = char + body if where == "before" else body + char
    # The gateway does not recover it: it is not JSON.
    assert _gateway_calls(_block(inner)) == []
    assert ce.fallback_repair_reason(_block(inner), DECLARED) == INVALID_JSON


@pytest.mark.parametrize("char", JSON_WHITESPACE.values(), ids=JSON_WHITESPACE.keys())
@pytest.mark.parametrize("body, expected", [
    (GOOD_CALL, None),
    ('{"name": "read_file", "arguments": {"path": "README.md", "n": NaN}}',
     f"the call holds {ce.NOT_FINITE}"),
    ("[1, 2]", NOT_AN_OBJECT_BLOCK),
    ("{nope", INVALID_JSON),
], ids=["valid-call", "NaN", "list", "broken"])
def test_conf2_json_whitespace_in_a_block_is_still_read_as_json(body, expected, char):
    """Control: the four characters JSON allows change nothing, before or
    after the value (the behaviour round 7 had for these)."""
    inner = char + char + body + char
    assert ce.fallback_repair_reason(_block(inner), DECLARED) == expected


@pytest.mark.parametrize("lead", ["", " \n"] + list(NOT_JSON_WHITESPACE.values()))
@pytest.mark.parametrize("body", [
    GOOD_CALL, "[1, 2]", '{"n": NaN}', "{nope", "", "```json\n" + GOOD_CALL + "\n```",
])
def test_conf2_a_block_is_never_called_only_not_a_valid_tool_call(body, lead):
    """The bare "not a valid tool call" gave the model nothing to fix. Every
    block the gateway does not take gets a reason that names the problem."""
    text = _block(lead + body)
    reason = ce.fallback_repair_reason(text, DECLARED)
    if _gateway_calls(text):
        assert reason is None
    else:
        assert reason is not None and reason != "not a valid tool call", reason


# Fallback and native, the same text: as the whole block in fallback mode,
# as the arguments in native mode. Each mode must give the same KIND of
# reason (validity first, then what valid JSON holds, then whether it is
# one object).
NOT_JSON, HOLDS, NOT_AN_OBJECT = "not JSON", "holds", "not an object"
SAME_TEXT = [
    (" " + '{"path": "README.md"}', NOT_JSON),
    ("\x0c" + '{"path": "README.md", "n": NaN}', NOT_JSON),
    (" " + '{"path": "README.md", "n": NaN}', NOT_JSON),
    ("　" + "[1, 2]", NOT_JSON),
    ("\x0b" + '"a.txt"', NOT_JSON),
    ('{"path": "README.md", "n": 1e999}' + " ", NOT_JSON),
    ('{"path": "README.md", "n": NaN, }', NOT_JSON),
    (' \t\r\n{"path": "README.md", "n": NaN}\n ', HOLDS),
    ('\n{"path": "README.md", "n": 1e999}\t', HOLDS),
    ("\n[1, 2]\t", NOT_AN_OBJECT),
    (' "a.txt"\r\n', NOT_AN_OBJECT),
]
SAME_TEXT_IDS = [
    "nbsp-object", "form-feed-NaN", "u2028-NaN", "u3000-list", "vt-string",
    "1e999-then-nbsp", "NaN-then-syntax-error", "json-ws-NaN", "json-ws-1e999",
    "json-ws-list", "json-ws-string",
]


def _fallback_kind(reason: str | None) -> str | None:
    if reason == INVALID_JSON:
        return NOT_JSON
    if reason is not None and reason.startswith("the call holds "):
        return HOLDS
    if reason == NOT_AN_OBJECT_BLOCK:
        return NOT_AN_OBJECT
    return reason


def _native_kind(content: str) -> str:
    if content.startswith("Error: the arguments for read_file are not valid JSON"):
        return NOT_JSON
    if content.startswith("Error: invalid arguments for read_file: they hold "):
        return HOLDS
    if content.startswith("Error: invalid arguments for read_file: they are JSON but "
                          "not one JSON object."):
        return NOT_AN_OBJECT
    return content


@pytest.mark.parametrize("text, kind", SAME_TEXT, ids=SAME_TEXT_IDS)
async def test_conf2_fallback_and_native_give_the_same_reason_for_the_same_text(
        tmp_path, repo, runtimes, text, kind):
    fallback = _fallback_kind(ce.fallback_repair_reason(_block(text), DECLARED))

    model = ScriptedModel([Reply(tool_calls=[call("read_file", text)]), Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    [result] = tool_turns(runtime, sid)
    assert result["meta"]["ok"] is False
    native = _native_kind(result["content"])

    assert (fallback, native) == (kind, kind)


async def test_conf2_the_model_is_told_a_block_after_a_no_break_space_is_invalid_json(
        tmp_path, repo, runtimes):
    """The finder's case end to end: the repair turn the model receives."""
    content = "<tool_call> " + GOOD_CALL + "</tool_call>"
    model = ScriptedModel([Reply(content=content), Reply(content="sorry, plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    [repair] = [t for t in runtime.db.list_harness_turns(sid)
                if t["meta"].get("synthetic") == "fallback_repair"]
    assert repair["meta"]["reason"] == INVALID_JSON
    # The turn sent to the model starts with the repair note (the per-turn
    # <harness_status> reminder follows it).
    assert model.payloads[1]["messages"][-1]["content"].startswith(
        f"Your tool call could not be parsed: {INVALID_JSON}. Reply with exactly one "
        "<tool_call>{...}</tool_call> block per call, JSON only.")


# == same class: what may follow a call is the gateway's whitespace, not str.strip()'s ========


def test_same_class_the_whitespace_rule_is_the_gateways():
    assert ce.JSON_WHITESPACE == gateway_middleware._WS


@pytest.mark.parametrize("char", NOT_JSON_WHITESPACE.values(), ids=NOT_JSON_WHITESPACE.keys())
@pytest.mark.parametrize("text", [
    GOOD_BLOCK + "{c}",
    GOOD_BLOCK + "\n{c}\n",
    GOOD_BLOCK + "\n" + GOOD_BLOCK + "{c}",
], ids=["after", "after-on-its-own-line", "after-two-calls"])
def test_same_class_non_json_whitespace_after_a_call_is_text_after_the_call(text, char):
    reply = text.replace("{c}", char)
    # The gateway gives the calls back as text: nothing is run.
    assert _gateway_calls(reply) == []
    assert ce.fallback_repair_reason(reply, DECLARED) == TEXT_AFTER


# Pieces a fallback reply is built from: calls, a broken block, prose, a
# fence line, and whitespace of both kinds.
REPLY_PIECES = ([GOOD_BLOCK, "<tool_call>{nope}</tool_call>", "text", "```", "\n", ""]
                + list(JSON_WHITESPACE.values()) + list(NOT_JSON_WHITESPACE.values()))


def test_same_class_a_reply_the_gateway_takes_no_call_from_always_gets_a_reason():
    """Every reply of up to three pieces: when the gateway recovers no call
    from a reply that has a <tool_call> block outside a fence, the model is
    told why. A None here ends the run on a reply holding an unrun call."""
    untold = []
    for first in REPLY_PIECES:
        for second in REPLY_PIECES:
            for third in REPLY_PIECES:
                reply = first + second + third
                if not ce._has_tag_outside_fences(reply) or _gateway_calls(reply):
                    continue
                if ce.fallback_repair_reason(reply, DECLARED) is None:
                    untold.append(reply)
    assert untold == []


@pytest.mark.parametrize("text", [
    GOOD_BLOCK + " \t\r\n",
    GOOD_BLOCK + "\n\n" + GOOD_BLOCK + "\n",
    "I will read it.\n" + GOOD_BLOCK + "\r\n",
    " " + GOOD_BLOCK,                    # before the call: the line rule, not this one
])
def test_same_class_json_whitespace_after_a_call_is_still_fine(text):
    """Control: replies the gateway does recover calls from need no repair."""
    assert _gateway_calls(text)
    assert ce.fallback_repair_reason(text, DECLARED) is None


async def test_same_class_the_model_is_told_about_a_no_break_space_after_its_call(
        tmp_path, repo, runtimes):
    """End to end: the run used to end on this reply ("final") with the
    call never run and the model never told why."""
    content = GOOD_BLOCK + " "
    model = ScriptedModel([Reply(content=content), Reply(content="sorry, plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert tool_turns(runtime, sid) == []
    [repair] = [t for t in runtime.db.list_harness_turns(sid)
                if t["meta"].get("synthetic") == "fallback_repair"]
    assert repair["meta"]["reason"] == TEXT_AFTER
    assert len(model.payloads) == 2
