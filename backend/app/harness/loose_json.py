"""A tool call whose JSON is broken only by its quotes (pure).

Small models forget to escape the quotes in the text they hand over, or put
the text in single quotes. Seen with Qwen2.5-Coder 3B:

    {"name": "edit_file", "arguments": {"path": "index.html",
     "old_text": "<a href="/">Home</a>", "new_text": "<a href="/help">Help</a>"}}

    {"name": "write_file", "arguments": {"path": "config.json", "content": '{"port": 8080}'}}

read_call tries every quote that could end a text: one after which another
parameter or the end of the call follows. The call is read when there is
exactly ONE way through it. With two, which one was meant is a guess, and a
guess could write the wrong thing into a file. So a way that leads to
something this tool does not have, or that cannot be read for certain, is not
left out: it could be the one that was meant, and then nothing is read. Only
a way without a parameter the tool requires is: taking `a", "old_text": "b`
for a path is always possible, and never what was meant.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator

MAX_TRIES = 20_000          # quotes looked at for one call; hostile text has more

_KEY = re.compile(r"\s{0,200}[\"']([\w-]{1,60})[\"']\s{0,20}:\s{0,200}")
_NEXT = re.compile(r"\s{0,200}([,}])")
_CLOSE = re.compile(r"\s{0,200}\}")
_TEXT_ENDS = re.compile(
    r"\s{0,200}(?:,\s{0,200}[\"'][\w-]{1,60}[\"']\s{0,20}:|(?:,\s{0,200})?\})")
_JSON = json.JSONDecoder()


_UNSURE = object()          # a text that could mean two things


class _Unreadable(Exception):
    """A value on some way is not JSON at all, or there are too many ways."""


def read_call(text: str, at: int, tool: str, schema, *, name_keys=(), argument_keys=(),
              ends: Callable[[int], bool]) -> tuple[dict, int] | None:
    """(arguments, where the call ends) of the call to `tool` that starts at
    text[at], or None when there is no way, or more than one, to read it.

    With name_keys the call is {"name": "<tool>", "arguments": {...}}, without
    them the arguments alone. ends(i) says whether a call may be over at i."""
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict) or text[at:at + 1] != "{":
        return None
    required = schema.get("required")
    required = {key for key in required if isinstance(key, str)} \
        if isinstance(required, list) else set()
    names = (tool, f"functions.{tool}")
    tries = [0]

    def arguments(start: int) -> Iterator[tuple[object, int]]:
        for found, end in _members(text, start + 1, {}, lambda at, _: _values(text, at, tries)):
            if required <= found.keys():
                yield found, end

    def outer(start: int, key: str) -> Iterator[tuple[object, int]]:
        if key in argument_keys and text[start:start + 1] == "{":
            yield from arguments(start)
        elif key in name_keys:                  # a name holds no quotes: one way
            yield from ((name, start + len(name) + 2) for name in names
                        if text.startswith(f'"{name}"', start))
        else:
            yield from _values(text, start, tries)

    read = None
    try:
        for found, end in _members(text, at + 1, {}, outer) if name_keys else arguments(at):
            if read is not None or not ends(end):
                return None
            read = found, end
    except (_Unreadable, RecursionError):
        return None
    if read is None:
        return None
    found, end = read
    if name_keys:
        if len(found) != 2 or not any(value in names for value in found.values()
                                      if isinstance(value, str)):
            return None
        found = next((value for value in found.values() if isinstance(value, dict)), None)
    if not found or not found.keys() <= properties.keys() or _UNSURE in found.values():
        return None
    return found, end


def _members(text: str, at: int, found: dict, value_at) -> Iterator[tuple[dict, int]]:
    """Every way to read the rest of an object, from one of its keys on."""
    key = _KEY.match(text, at)
    if key is None:
        return
    name = key[1] + " again" if key[1] in found else key[1]     # no tool has that
    for value, end in value_at(key.end(), key[1]):
        after = _NEXT.match(text, end)
        if after is None:
            continue
        now = {**found, name: value}
        if after[1] == ",":
            yield from _members(text, after.end(), now, value_at)
            after = _CLOSE.match(text, after.end())          # {"a": 1,}
        if after is not None:
            yield now, after.end()


def _values(text: str, at: int, tries: list[int]) -> Iterator[tuple[object, int]]:
    """Every way to read one value: a text to each quote that could end it,
    anything else as the JSON it is."""
    quote = text[at:at + 1]
    if quote not in ('"', "'"):
        try:
            value = _JSON.raw_decode(text, at)
        except (ValueError, RecursionError):
            raise _Unreadable from None
        yield value
        return
    end = text.find(quote, at + 1)
    while end >= 0:
        tries[0] += 1
        if tries[0] > MAX_TRIES:
            raise _Unreadable
        if not _escaped(text, end) and _TEXT_ENDS.match(text, end + 1):
            yield _text(text[at + 1:end], quote), end + 1
        end = text.find(quote, end + 1)


def _escaped(text: str, at: int) -> bool:
    before = at
    while before and text[before - 1] == "\\":
        before -= 1
    return (at - before) % 2 == 1


def _text(raw: str, quote: str) -> object:
    """What a text means that is not written as JSON wants it. _UNSURE when
    that is not certain."""
    if quote == '"':
        try:
            return json.loads(f'"{raw}"', strict=False)      # nothing wrong with this one
        except ValueError:
            pass
        if re.match(r'""(?!")', raw) or ('"""' in raw and re.search(r'(?<!")""$', raw)):
            # Three quotes where four belong ("""Doc.""" as the whole value),
            # or Python's own way to write a long text.
            return _UNSURE
    if "\\" not in raw:
        return raw
    if "\n" in raw:
        return _UNSURE      # is \n a line break here too, or part of the code?
    if '\\"' in raw and re.search(r'(?<!\\)"', raw):
        return _UNSURE      # the same for \" beside a plain "
    plain = raw.replace("\\'", "'") if quote == "'" else raw
    try:
        return json.loads('"' + re.sub(r'(?<!\\)((?:\\\\)*)"', r'\1\\"', plain) + '"', strict=False)
    except ValueError:
        return _UNSURE      # an escape JSON does not have
