"""Tool calls a model wrote as plain text, in a form Manifold does not run (pure).

A call runs when the model server hands it over as a structured call, or when
the reply ends with <tool_call>{...}</tool_call> blocks (gateway_middleware.
LeakedToolCallFilter). Many open models write something else. Seen with
Qwen2.5-Coder, 7B and 1.5B:

    write_file {"path": "hello.py", "content": "..."}

    ```json
    {"name": "read_file", "arguments": {"path": "calc.py"}}
    ```

Such a reply held no call, so it was taken for the final answer: the session
ended "completed" with nothing done.

find_stray_calls finds these calls. It runs nothing and decides nothing,
because the same text also appears when a model explains a call or quotes a
file. HarnessRuntime._after_reply decides: the model is told that nothing
ran, and a call it then sends again is run.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from collections.abc import Mapping
from functools import lru_cache
from typing import NamedTuple

from app.gateway_middleware import missing_required, repair_arguments
from app.harness.loose_json import read_call


class StrayCalls(NamedTuple):
    tools: list[str]                 # every tool named, in the order written
    calls: list[tuple[str, dict]]    # (tool, arguments) of the readable ones
    before: str                      # the reply up to the first call
    problem: str | None              # why they cannot run as written, or None


class _Read(NamedTuple):
    """What stands at one place where a call could start. No tools: it was
    something else, and the search goes on from `end`."""
    end: int
    tools: list[str] = []
    calls: list[tuple[str, dict]] = []
    problem: str | None = None


TEXT_AFTER = "there is other text after it"
TEXT_BETWEEN = "there is other text between the calls"

_NAME_KEYS = ("name", "tool", "tool_name", "function", "action")
_ARGUMENT_KEYS = ("arguments", "parameters", "args", "input", "action_input", "tool_input")

# Every repeat below is bounded, or a single class of characters: replies are
# untrusted text, and an open repeat inside another takes minutes on a long
# line of spaces.

# What models put before a call: a code fence, a list or quote mark, a heading,
# a tag, a label. On the call's own line or on the lines just above it.
_OPENER = (r"(?:`{3,8}[\w-]{0,20}|~{3,8}[\w-]{0,20}|`|\*\*|[-*>]|#{1,4}"
           r"|<\|?(?:tool_calls?|tools?|function_calls?|python_tag|action)\|?>"
           r"|\[TOOL_CALLS\]|(?:Action|Tool|Call|Function)[ \t]{0,4}:)")
_LINE_START = rf"^(?:[ \t]{{0,8}}{_OPENER}[ \t]{{0,8}}\n{{0,2}}){{0,4}}[ \t]{{0,8}}"
# Between a tool's name and the JSON of its arguments.
_ARGUMENTS_FOLLOW = re.compile(
    r"(?:`|\*\*)?\s{0,8}(?:\[ARGS\]|:|\(|=>|->)?\s{0,8}"
    r"(?:(?:Action Input|Arguments|Args|Input|Parameters)[ \t]{0,4}:\s{0,8})?"
    r"(?:`{3,8}[\w-]{0,20}\s{0,8})?(?=\{)")
# What may stand after a call without being text of its own.
_MARKS = re.compile(
    r"(?:[\s`~*)\],;]"
    r"|</?\|?/?(?:tool_calls?|tools?|function_calls?|function|invoke|action|python_tag"
    r"|im_end|eom_id|eot_id|end_of_turn|endoftext)\|?>)*")

_SURPLUS = re.compile(r"\s{0,20}\}?")        # one closing brace too many
_JSON = json.JSONDecoder(strict=False)       # a raw line break in a string is just that
_DOUBLED = re.compile(r"\{\s*(?=\{)")
_PARAMETER = re.compile(r"<parameter(?:=| name=\")([\w-]{1,60})\"?>")


# The start of a JSON call, up to its first key: {"..., {{"... or [{"...
_CALL_OPENING = re.compile(r"(?:\[\s*)?\{\s*(?:\{\s*)?(?=\")")


@lru_cache(maxsize=64)
def _patterns(tools: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern]:
    """(where a call could start, `"name": "<tool>"`), for one set of tools."""
    names = "|".join(sorted(map(re.escape, tools), key=len, reverse=True)) or r"(?!)"
    starts = re.compile(
        rf"{_LINE_START}(?:(?P<json>[\[{{])"
        rf"|<(?:function=|function name=\"|invoke name=\")(?P<tag>{names})\"?>"
        rf"|(?:functions\.)?(?P<name>{names})(?![\w.]))", re.M)
    pair = re.compile(
        rf'"(?:{"|".join(_NAME_KEYS)})"\s*:\s*"(?:functions\.)?(?P<name>{names})"')
    return starts, pair


def find_stray_calls(text, declared: Mapping[str, dict]) -> StrayCalls | None:
    """The tool calls written in `text` in a form that does not run, or None.
    `declared` is {tool name: parameters schema}. Each call must start its
    own line: "you could use read_file {...}" is prose."""
    if not isinstance(text, str) or not (
            '"arguments"' in text or any(name in text for name in declared)):
        return None
    starts, pair = _patterns(tuple(declared))
    last_pair = max((m.start() for m in pair.finditer(text)), default=-1)

    def broken_tool(at: int) -> str | None:
        """The tool that broken JSON at `at` was a call to, or None."""
        opening = _CALL_OPENING.match(text, at)
        if opening is None:
            return None
        named = pair.match(text, opening.end())
        if named is None and at < last_pair and text.startswith(
                ('"arguments"', '"parameters"'), opening.end()):
            named = pair.search(text, opening.end())    # the name comes last
        return named["name"] if named else None

    tools: list[str] = []
    calls: list[tuple[str, dict]] = []
    problem = None
    first = end = at = 0
    while (start := starts.search(text, at)) is not None:
        if start["json"]:
            read = _json_calls(text, start.start("json"), declared, broken_tool)
        elif start["tag"]:
            read = _tag_call(text, start["tag"], start.end(), declared)
        else:
            read = _named_call(text, start["name"], start.start("name"), declared)
        at = read.end
        if not read.tools:
            continue
        if not tools:
            first = start.start()
        elif _MARKS.fullmatch(text, end, start.start()) is None:
            problem = problem or TEXT_BETWEEN
        tools += read.tools
        calls += read.calls
        problem = problem or read.problem
        end = read.end
    if not tools:
        return None
    if problem is None and _MARKS.fullmatch(text, end) is None:
        problem = TEXT_AFTER
    return StrayCalls(tools, calls, text[:first].rstrip(), problem)


# -- the forms --------------------------------------------------------------------


def _json_calls(text: str, at: int, declared, broken_tool) -> _Read:
    """{"name": "read_file", "arguments": {...}}: one, a list, or several in
    a row."""
    calls: list[tuple[str, dict]] = []
    end = at + 1
    while text[at:at + 1] in ("{", "["):
        try:
            value, stop = _json_at(text, at)
        except (ValueError, RecursionError) as exc:
            name = broken_tool(at) if not calls else None
            if name is None:
                break
            return _broken_call(text, at, name, exc, declared,
                                lambda value: _calls_in(value, declared))
        found = _calls_in(value, declared)
        if not calls and not found:
            return _Read(stop)
        if not found:
            break
        calls += found
        end = stop
        at = _MARKS.match(text, stop).end()
    return _Read(end, [name for name, _ in calls], calls)


def _named_call(text: str, name: str, at: int, declared) -> _Read:
    """read_file {"path": "a.py"}, or read_file(path="a.py")."""
    after = at + len(name)
    follow = _ARGUMENTS_FOLLOW.match(text, after)
    if follow is None:
        return _python_call(text, name, at, declared)

    def arguments_in(value) -> list[tuple[str, dict]]:
        if _fits(declared[name], value):
            return [(name, value)]
        inner = value.get("arguments", value.get("parameters")) if isinstance(value, dict) else None
        return [(name, inner)] if _fits(declared[name], inner) else []

    try:
        value, end = _json_at(text, follow.end())
    except (ValueError, RecursionError) as exc:
        return _broken_call(text, follow.end(), name, exc, declared, arguments_in, bare=True)
    calls = arguments_in(value)
    return _Read(end, [name] if calls else [], calls)


def _python_call(text: str, name: str, at: int, declared) -> _Read:
    """read_file(path="a.py") with plain values. read_file(path) is code
    being shown, not a call."""
    after = at + len(name)
    if re.compile(r"\(\s{0,8}\w{1,60}\s{0,8}=(?!=)").match(text, after) is None:
        return _Read(after)
    depth = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(text[at:]).readline):
            if token.type != tokenize.OP:
                continue
            depth += (token.string in "([{") - (token.string in ")]}")
            if depth == 0 and token.string == ")":
                end = at
                for _ in range(token.end[0] - 1):
                    end = text.index("\n", end) + 1
                end += token.end[1]
                call = ast.parse(text[at:end], mode="eval").body
                arguments = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
                if call.args or not _fits(declared[name], arguments):
                    return _Read(end)
                return _Read(end, [name], [(name, arguments)])
    except (SyntaxError, tokenize.TokenError, RecursionError, MemoryError):
        return _Read(len(text), [name], problem="its arguments could not be read")
    except ValueError:                       # a value that is not a plain one
        pass
    return _Read(after)


def _tag_call(text: str, name: str, at: int, declared) -> _Read:
    """<function=read_file>, then JSON or <parameter=path>a.py</parameter>,
    then </function>."""
    close = re.compile(r"</(?:function|invoke)>").search(text, at)
    end = close.end() if close else len(text)
    body = text[at:close.start() if close else end]
    if body.lstrip().startswith("{"):
        arguments, _, _ = repair_arguments(body)
        if arguments is None:
            return _Read(end, [name], problem="its arguments are not valid JSON")
        return _Read(end, [name], [(name, arguments)])
    properties = _properties(declared[name])
    arguments = {}
    opening = _PARAMETER.search(body)
    while opening and (stop := body.find("</parameter>", opening.end())) >= 0:
        key = opening[1]
        value = body[opening.end():stop].removeprefix("\n").removesuffix("\n")
        kind = properties[key].get("type") if isinstance(properties.get(key), dict) else None
        if kind is not None and "string" not in (kind if isinstance(kind, list) else [kind]):
            try:
                value = json.loads(value)
            except ValueError:
                pass                         # the tool's own check says what is wrong
        arguments[key] = value
        opening = _PARAMETER.search(body, stop)
    return _Read(end, [name], [(name, arguments)])


# -- helpers ----------------------------------------------------------------------


def _json_at(text: str, at: int) -> tuple[object, int]:
    """The JSON value that starts at `at` and where it ends; ValueError when
    it is broken. {{...}} is read as {...}: Qwen2.5-Coder's chat template
    shows calls with doubled braces, and the model copies them."""
    doubled = _DOUBLED.match(text, at)
    value, end = _JSON.raw_decode(text, doubled.end() if doubled else at)
    if doubled:
        end = re.compile(r"\s*\}?").match(text, end).end()
    return value, end


def _broken_call(text: str, at: int, name: str, error: Exception, declared, calls_in,
                 *, bare: bool = False) -> _Read:
    """A call to `name` whose JSON does not parse: read with the gateway's
    own repairs (a trailing comma) when it is the last thing in the reply, or
    when only its quotes are wrong and it can be read in one way
    (loose_json.py); else named with what is wrong with it. Nothing after it
    can be trusted then. bare: the arguments alone."""
    end = text.rfind("}") + 1
    value, _, _ = repair_arguments(text[at:end]) if end > at else (None, "", False)
    calls = calls_in(value) if value is not None else []
    if calls:
        return _Read(end, [name], calls)

    def ends(at: int) -> bool:
        """Only marks follow, or another call on a line of its own."""
        after = _MARKS.match(text, _SURPLUS.match(text, at).end()).end()
        return after == len(text) or ("\n" in text[at:after]
                                      and _CALL_OPENING.match(text, after) is not None)

    read = read_call(text, at, name, declared[name], ends=ends,
                     name_keys=() if bare else _NAME_KEYS,
                     argument_keys=() if bare else _ARGUMENT_KEYS)
    if read is not None:
        arguments, end = read
        return _Read(_SURPLUS.match(text, end).end(), [name], [(name, arguments)])
    why = "its JSON is not valid"
    if isinstance(error, json.JSONDecodeError):
        near = " ".join(text[max(at, error.pos - 30):error.pos].split())
        why += f" ({error.msg} after {near!r})"
    return _Read(len(text), [name], problem=why)


def _calls_in(value, declared) -> list[tuple[str, dict]]:
    """The calls a JSON value holds; [] when any part of it is not one."""
    if isinstance(value, dict) and isinstance(value.get("tool_calls"), list):
        value = value["tool_calls"]
    calls = [_call_of(item, declared) for item in (value if isinstance(value, list) else [value])]
    return calls if all(calls) else []


def _call_of(item, declared) -> tuple[str, dict] | None:
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict):    # {"type": "function", "function": {...}}
        item = item["function"]
    name = next((item[k] for k in _NAME_KEYS if isinstance(item.get(k), str)), "")
    name = name.removeprefix("functions.")
    key = next((k for k in _ARGUMENT_KEYS if k in item), None)
    if key is None:
        # {"name": "git_status"}: only a call when the tool needs nothing.
        bare = len(item) == 1 and name in declared and not missing_required(declared[name], {})
        return (name, {}) if bare else None
    arguments = item[key]
    if isinstance(arguments, str):
        arguments, _, _ = repair_arguments(arguments)
    if name in declared and _fits(declared[name], arguments):
        return name, arguments
    # Exactly the shape of a call, though the tool or its arguments do not
    # exist: the model has to hear that, so it counts.
    exact = isinstance(arguments, dict) and item.keys() - {"id", "type"} == {"name", "arguments"}
    return (name, arguments) if name and exact else None


def _properties(schema) -> dict:
    """The tool's parameters by name. An MCP server's schema can be anything."""
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return properties if isinstance(properties, dict) else {}


def _fits(schema, arguments) -> bool:
    """Whether these could be the tool's arguments. The tool's declaration
    quoted in an answer ({"type": "object", "properties": ...}) is not."""
    return isinstance(arguments, dict) and (
        not arguments or any(key in _properties(schema) for key in arguments))
