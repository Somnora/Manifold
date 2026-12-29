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

The same happens with every model whose server was started without the parser
for it. Then the call stands there as the model's chat template writes it, and
each family has its own way (Phase 392):

    <tool_call>read_file<arg_key>path</arg_key><arg_value>calc.py</arg_value></tool_call>
    <|tool_call>call:read_file{path:<|"|>calc.py<|"|>}<tool_call|>
    <|tool_call_start|>[read_file(path='calc.py')]<|tool_call_end|>

find_stray_calls finds these calls. It runs nothing and decides nothing,
because the same text also appears when a model explains a call or quotes a
file. HarnessRuntime._after_reply decides: the model is told that nothing
ran, and a call it then sends again is run.
"""

from __future__ import annotations

import ast
import html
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
_UNREADABLE = "its arguments could not be read"

_NAME_KEYS = ("name", "tool", "tool_name", "function", "action")
_ARGUMENT_KEYS = ("arguments", "parameters", "args", "input", "action_input", "tool_input")

# Every repeat below is bounded, or a single class of characters: replies are
# untrusted text, and an open repeat inside another takes minutes on a long
# line of spaces.

# What models put before a call: a code fence, a list or quote mark, a heading,
# a tag, a label. On the call's own line or on the lines just above it.
# The tags are words, or tokens of the model's own: <tool_call>, <|tool_call>,
# <TOOLCALL>, <tool_calls:opensource>, <|tool_calls_section_begin|> (Kimi),
# <minimax:tool_call>, <｜tool▁call▁begin｜> and <｜DSML｜tool_calls> (DeepSeek).
_SPACE = r"(?:[a-z]{2,12}[:_]|｜DSML｜ ?)?"     # what some put before a tag's name
_TAG_NAMES = (r"(?:tool[_▁]calls?(?:[_▁]section)?(?:[_▁](?:begin|start|end))?(?::opensource)?"
              r"|tool_sep(?::opensource)?|TOOLCALL|tools?|function_calls?|calls|python_tag"
              r"|action(?:_start|_end)?|plugin)")
_OPENER = (r"(?:`{3,8}[\w-]{0,20}|~{3,8}[\w-]{0,20}|`|\*\*|[-*>]|#{1,4}"
           rf"|<{_SPACE}[|｜]?{_TAG_NAMES}[|｜]?>|function<｜tool▁sep｜>"
           r"|\[TOOL_CALLS\]|(?:Action|Tool|Call|Function)[ \t]{0,4}:)")
_LINE_START = rf"^(?:[ \t]{{0,8}}{_OPENER}[ \t]{{0,8}}\n{{0,2}}){{0,4}}[ \t]{{0,8}}"
# Between a tool's name and the JSON of its arguments.
_ARGUMENTS_FOLLOW = re.compile(
    r"(?:`|\*\*)?\s{0,8}(?::\d{1,4}<\|tool_call_argument_begin\|>|<｜tool▁sep｜>"
    r"|\[ARGS\]|:|\(|=>|->)?\s{0,8}"
    r"(?:(?:Action Input|Arguments|Args|Input|Parameters)[ \t]{0,4}:\s{0,8})?"
    r"(?:`{3,8}[\w-]{0,20}\s{0,8})?(?=\{)")
# What may stand after a call without being text of its own.
_MARKS = re.compile(
    r"(?:[\s`~*)\],;]|\[TOOL_CALLS\]"
    rf"|</?{_SPACE}[|｜]?/?(?:{_TAG_NAMES}|function|invoke"
    r"|im_end|eom_id|eot_id|end_of_turn|endoftext|endofassistant)[|｜]?>)*")

_SURPLUS = re.compile(r"\s{0,20}\}?")        # one closing brace too many
_JSON = json.JSONDecoder(strict=False)       # a raw line break in a string is just that
_DOUBLED = re.compile(r"\{\s*(?=\{)")
_PARAMETER = re.compile(
    rf"<(?P<tag>{_SPACE}param(?:eter)?)(?:=| name=\")(?P<key>[\w-]{{1,60}})\"?"
    r"(?: string=\"(?:true|false)\")?>")
_CDATA = re.compile(r"\s{0,8}<!\[CDATA\[(.*?)\]\]>\s{0,8}", re.S)
_CLOSE = re.compile(rf"</{_SPACE}(?:function|invoke)>")
# GLM, and Hunyuan with a mark behind the name.
_ARG_KEY = re.compile(
    r"\s{0,8}(?:<tool_sep(?::opensource)?>\s{0,8})?<(?P<tag>arg_key(?::opensource)?)>\s{0,8}"
    r"(?P<key>[\w-]{1,60})\s{0,8}</(?P=tag)>\s{0,8}<(?P<value>arg_value(?::opensource)?)>")
_NO_ARGUMENTS = re.compile(r"\s{0,8}(?:<tool_sep(?::opensource)?>\s{0,8})?</tool_call(?::opensource)?>")
# Gemma 4: a string, the name of a value, or a bracket.
_GEMMA_PART = re.compile(
    r"<\|\"\|>(?P<text>.*?)<\|\"\|>|(?P<key>[\w$.-]{1,60})(?=\s{0,4}:)|(?P<bracket>[{}\[\]])", re.S)
_WORDS = {"true": True, "false": False, "null": None}      # JSON's, in a Python call


# The start of a JSON call, up to its first key: {"..., {{"... or [{"...
_CALL_OPENING = re.compile(r"(?:\[\s*)?\{\s*(?:\{\s*)?(?=\")")


@lru_cache(maxsize=64)
def _patterns(tools: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern, re.Pattern]:
    """(where a call could start, the same behind the closing tag of another
    one, `"name": "<tool>"`), for one set of tools."""
    names = "|".join(sorted(map(re.escape, tools), key=len, reverse=True)) or r"(?!)"
    call = (rf"(?:(?P<list>\[)(?=\s{{0,8}}(?:{names})\()|(?P<json>[\[{{])"
            rf"|<(?:function=|function name=\"|{_SPACE}invoke name=\")(?P<tag>{names})\"?>"
            rf"|(?:functions\.|call:)?(?P<name>{names})(?![\w.]))")
    pair = re.compile(
        rf'"(?:{"|".join(_NAME_KEYS)})"\s*:\s*"(?:functions\.)?(?P<name>{names})"')
    return re.compile(_LINE_START + call, re.M), re.compile(call), pair


def find_stray_calls(text, declared: Mapping[str, dict]) -> StrayCalls | None:
    """The tool calls written in `text` in a form that does not run, or None.
    `declared` is {tool name: parameters schema}. Each call must start its
    own line: "you could use read_file {...}" is prose."""
    if not isinstance(text, str) or not (
            '"arguments"' in text or any(name in text for name in declared)):
        return None
    starts, next_one, pair = _patterns(tuple(declared))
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

    def find_start() -> re.Match | None:
        """Each call starts its own line, but for one right behind the mark of
        another: </tool_call><tool_call>, or Mistral's [TOOL_CALLS]."""
        if tools and at == end:
            after = _MARKS.match(text, end).end()
            if re.search(r"<|\[T", text[end:after]) and (found := next_one.match(text, after)):
                return found
        return starts.search(text, at)

    while (start := find_start()) is not None:
        if start["list"]:
            read = _python_list(text, start.start("list"), declared)
        elif start["json"]:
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
    if _ARG_KEY.match(text, after) or _NO_ARGUMENTS.match(text, after):
        return _arg_key_call(text, name, after, declared)
    if text.endswith("call:", 0, at) and text.startswith("{", after):
        return _gemma_call(text, name, after)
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
    if text.startswith("()", after) and text.endswith(">", 0, at):    # between tags
        return (_Read(after) if missing_required(declared[name], {})
                else _Read(after + 2, [name], [(name, {})]))
    if re.compile(r"\(\s{0,8}\w{1,60}\s{0,8}=(?!=)").match(text, after) is None:
        return _Read(after)
    try:
        end = _python_end(text, at)
        call = _python_values(ast.parse(text[at:end], mode="eval").body, declared)
    except (SyntaxError, tokenize.TokenError, RecursionError, MemoryError):
        return _Read(len(text), [name], problem=_UNREADABLE)
    except ValueError:                       # a value that is not a plain one
        return _Read(after)
    return _Read(end, [name], [call]) if call and _fits(declared[name], call[1]) else _Read(end)


def _python_list(text: str, at: int, declared) -> _Read:
    """[read_file(path="a.py"), git_status()]: Llama 4 and LFM2."""
    try:
        end = _python_end(text, at)
        calls = [_python_values(item, declared)
                 for item in ast.parse(text[at:end], mode="eval").body.elts]
    except (SyntaxError, tokenize.TokenError, RecursionError, MemoryError):
        name = re.compile(r"\w+").search(text, at)[0]
        return _Read(len(text), [name], problem=_UNREADABLE)
    except ValueError:
        return _Read(at + 1)
    if not all(call and _fits(declared[call[0]], call[1]) for call in calls):
        return _Read(end)
    return _Read(end, [name for name, _ in calls], calls)


def _python_end(text: str, at: int) -> int:
    """Where the bracket closes that is the first one at `at`."""
    depth = 0
    for token in tokenize.generate_tokens(io.StringIO(text[at:]).readline):
        if token.type != tokenize.OP:
            continue
        depth += (token.string in "([{") - (token.string in ")]}")
        if depth == 0 and token.string in ")]}":
            end = at
            for _ in range(token.end[0] - 1):
                end = text.index("\n", end) + 1
            return end + token.end[1]
    raise ValueError("no bracket closes")


def _python_values(call: ast.AST, declared) -> tuple[str, dict] | None:
    """(name, arguments) of `name(key=value)`, None when it is no call of a
    tool; ValueError when a value is not a plain one."""
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.args or call.func.id not in declared
            or any(k.arg is None for k in call.keywords)):          # **more
        return None
    name, arguments = call.func.id, {}
    for key, node in ((k.arg, k.value) for k in call.keywords):
        value = (_WORDS[node.id] if isinstance(node, ast.Name) and node.id in _WORDS
                 else ast.literal_eval(node))
        arguments[key] = _typed(value, key, declared[name]) if isinstance(value, str) else value
    return name, arguments


def _arg_key_call(text: str, name: str, at: int, declared) -> _Read:
    """<tool_call>read_file<arg_key>path</arg_key><arg_value>a.py</arg_value>,
    then </tool_call>: GLM, Ling, Hunyuan. A string stands there as it is."""
    arguments: dict = {}
    while (opening := _ARG_KEY.match(text, at)) is not None:
        stop = text.find(f"</{opening['value']}>", opening.end())
        if stop < 0:
            return _Read(len(text), [name], problem=_UNREADABLE)
        arguments[opening["key"]] = _typed(text[opening.end():stop], opening["key"], declared[name])
        at = stop + len(opening["value"]) + 3
    if not arguments and missing_required(declared[name], {}):
        return _Read(at)                     # its name between tags, nothing more
    return _Read(at, [name], [(name, arguments)])


def _gemma_call(text: str, name: str, at: int) -> _Read:
    """<|tool_call>call:read_file{path:<|"|>a.py<|"|>,line:3}<tool_call|>: JSON
    but for its quotes."""
    parts, depth, last = [], 0, at
    for part in _GEMMA_PART.finditer(text, at):
        parts.append(text[last:part.start()])
        last = part.end()
        if part["bracket"] is None:
            parts.append(json.dumps(part["key"] if part["text"] is None else part["text"]))
            continue
        parts.append(part["bracket"])
        depth += 1 if part["bracket"] in "{[" else -1
        if depth == 0:
            break
    try:
        return _Read(last, [name], [(name, json.loads("".join(parts)))])
    except (ValueError, RecursionError):
        return _Read(len(text), [name], problem=_UNREADABLE)


def _tag_call(text: str, name: str, at: int, declared) -> _Read:
    """<function=read_file>, then JSON or <parameter=path>a.py</parameter>,
    then </function>."""
    close = _CLOSE.search(text, at)
    inside = at
    while close and (packed := text.find("<![CDATA[", inside, close.start())) >= 0 \
            and (inside := text.find("]]>", packed)) >= 0:
        if inside > close.start():           # that one stands in a packed text
            close = _CLOSE.search(text, inside)
    end = close.end() if close else len(text)
    body = text[at:close.start() if close else end]
    if body.lstrip().startswith("{"):
        arguments, _, _ = repair_arguments(body)
        if arguments is None:
            return _Read(end, [name], problem="its arguments are not valid JSON")
        return _Read(end, [name], [(name, arguments)])
    arguments = {}
    opening = _PARAMETER.search(body)
    while opening:
        packed = _CDATA.match(body, opening.end()) if opening["tag"] == "param" else None
        stop = body.find(f"</{opening['tag']}>", packed.end() if packed else opening.end())
        if stop < 0:
            break
        value = body[opening.end():stop]
        # The line breaks around a value are the form's own. A file that is
        # written without them keeps the one at its end.
        if value.startswith("\n") or value.count("\n") == 1:
            value = value.removeprefix("\n").removesuffix("\n")
        if opening["tag"] == "param":        # MiniCPM 5 packs a text with a < in it
            value = packed[1] if packed else html.unescape(value)
        arguments[opening["key"]] = _typed(value, opening["key"], declared[name])
        opening = _PARAMETER.search(body, stop)
    return _Read(end, [name], [(name, arguments)])


# -- helpers ----------------------------------------------------------------------


def _typed(value: str, key: str, schema) -> object:
    """A value written as plain text: read as JSON where the tool's parameter
    is no string, or as Python, which many chat templates write (True)."""
    parameter = _properties(schema).get(key)
    kind = parameter.get("type") if isinstance(parameter, dict) else None
    if kind is not None and "string" not in (kind if isinstance(kind, list) else [kind]):
        for read in (json.loads, ast.literal_eval):
            try:
                return read(value.strip())
            except (ValueError, SyntaxError, RecursionError, MemoryError):
                pass                         # the tool's own check says what is wrong
    return value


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
