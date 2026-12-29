"""The context engine of the agent harness (Phase 119): what the model sees.

PURE. No I/O, no clocks, no database, no randomness. Every function takes
plain values (the session row and turn rows as dicts) and returns plain
values, so the same rows always render the same bytes.

Why this module exists: the KV prefix cache. vLLM's automatic prefix
caching and SGLang's RadixAttention reuse the attention state of the
longest token prefix a request shares with an earlier one. An agent loop
resends its whole history every step, so when request N+1 begins with the
exact bytes of request N, nearly all of its prompt is already computed.
Change one early byte (a timestamp in the system prompt, an old turn
rendered differently) and everything after it is recomputed, every step.
The rules that keep the prefix stable:

    1. messages[0] is the session's frozen system prompt, byte for byte,
       and native `tools` is the frozen tools_json. Neither is rebuilt
       from live state after the session is created.
    2. Every later message is a deterministic function of persisted turn
       rows: request N+1 is request N plus N's reply plus newer turns,
       until a compaction starts a new prefix epoch.
    3. Dynamic data (step count, git changes, tokens, spend) goes only in a
       reminder stored on the NEWEST turn before it is first sent. It is
       never changed afterwards, so it re-renders identically.

Also here: token accounting, compaction planning and the compaction block,
the tool-output spill text, and the reason a fallback-mode tool call could
not be parsed.

Turn rows are dicts with the keys: id, session_id, step_index, role
(user | assistant | tool | compaction), content, reasoning_content,
tool_calls (decoded list of {id, name, arguments}), tool_call_id,
tool_name, usage (dict or None), cached_tokens, meta (dict).

This module must never: read or write a file, call a model, touch the
database, read a clock or the environment, or render anything from live
state. Its callers do the I/O and pass the results in.
"""

from __future__ import annotations

import bisect
import hashlib
import html
import json
import math
import posixpath
import re
from typing import Callable, Mapping, NamedTuple

from app.chat_templates import NO_ANSWER
from app.gateway_middleware import (
    ESTIMATE_BYTES_PER_TOKEN,
    _partial_tag_suffix,
    answer_only,
    declared_tools as declared_tools_of,
    estimate_tokens,
    missing_required,
    parse_leaked_call,
    repair_arguments,
)

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

REMINDER_OPEN = "<harness_status>"
REMINDER_CLOSE = "</harness_status>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
COMPACTION_OPEN = "<compaction_summary"
COMPACTION_CLOSE = "</compaction_summary>"

# Adjacent user-role messages are joined with this (DESIGN 20.10).
USER_MERGE_SEPARATOR = "\n\n"

# Spill: every kept line is cut to this many characters.
SPILL_LINE_CAP = 400
LINE_TRUNCATED_MARKER = "[... line truncated]"
# How many lines the read_file pointer asks for at once.
SPILL_POINTER_SPAN = 200
# What read_file can show of a saved output (tools/files.py LINE_CHAR_CAP
# and READ_CAP_BYTES; a test keeps them equal). files.py imports this
# module, so the numbers cannot be imported from there. read_file has no
# column offset: a saved line longer than SPILL_WRAP_CHARS would be saved
# but unreadable past its first 2000 characters (review finding conf12),
# so spill() splits such lines before saving.
SPILL_WRAP_CHARS = 2000
SCRATCH_READ_CAP_BYTES = 4 * 1024 * 1024

# The deterministic "Files touched" list keeps at most this many paths.
ACTIVE_FILES_CAP = 50
FILE_WRITE_TOOLS = ("edit_file", "write_file")

# Compaction keeps a tail whose estimate, with the system prompt, the tools
# and the summary, fits in this share of the window (DESIGN 20.7).
COMPACTION_TAIL_FRACTION = 0.5

# How much of the window the kept tail's budget sets aside for the summary.
# The summarizing call may use min(max_output_tokens, 8192) tokens, but that
# cap also pays for the thinking a reasoning model does before it writes
# (answer_only removes it), and five short sections are far smaller.
# Reserving the whole cap left no room for any kept turn at every window
# below about 20K tokens (review finding conf10). An eighth of the window,
# never more than the cap, still keeps the full 8192 from a 64K window up.
# If a summary does come out longer, the run loop measures the context again
# after the compaction and pauses (context_exhausted) rather than send a
# request that does not fit.
SUMMARY_RESERVE_FRACTION = 0.125

# Put in front of a user message that compaction repeats after the summary
# (plan_compaction keeps the user's current request word for word): the
# summary also covers steps that came AFTER that message, so without this
# the model could read it as a new message and start the work again.
REPEATED_REQUEST_NOTE = ("[Manifold repeats the user's message below word for word. "
                         "The user sent it before some of the steps the summary "
                         "above covers; it is not a new message.]")

# A reported prompt below this share of our own estimate means the server
# cut the prompt without saying so (DESIGN 20.7, Ollama's small num_ctx).
TRUNCATION_RATIO = 0.5

# max_tokens is never pushed below this, even when the window is nearly full.
MIN_OUTPUT_TOKENS = 256
OUTPUT_HEADROOM_TOKENS = 256

# The reason given when the normalizer dropped a call the model never
# finished (the reply hit its token limit or the stream was cut).
DROPPED_CALL_REASON = ("the reply was cut off before the tool call was "
                       "complete")
# The reason given when a reply cut at its token limit holds only complete,
# well-placed calls. The middleware drops every leaked call of a reply that
# did not finish, complete or not; "cut off before the tool call was
# complete" would be false for these (review round 10, conf6).
TOKEN_LIMIT_REASON = ("the reply reached its token limit, so its tool calls "
                      "were not run; write them again")
# A reply cut at its token limit partway through what may have been an
# opening tag ("<", "<tool_c", ...). It may also be other markup ("<br>"),
# so it is not called a cut-off call for certain (round 11).
PARTIAL_TAG_REASON = ("the reply was cut off at its token limit just as it "
                      "may have been starting a tool call (it ends in {tail!r})")
# The gateway reads a block from <tool_call> to the next </tool_call>,
# wherever fences are. A tag shown in a code block and not closed there
# runs on past the code block, and a real call written after it becomes
# part of that one piece of text (review round 9, conf2).
TAG_OPEN_IN_CODE_BLOCK_REASON = (
    "a <tool_call> inside a code block is not closed before the code block "
    "ends, so the text after it up to the next </tool_call> (or the end of "
    "the reply), including a <tool_call> written after the code block, was "
    "read as one piece of text and not as a call")
# The honest answer when the gateway took no call but every block reads as
# a well-placed call: the two parsers disagree somewhere, and the model
# is told what is certain and what the format is, never nothing (round 9).
UNRECOVERED_CALL_REASON = (
    "no call could be taken from the reply; write each call as its own "
    "<tool_call> block on its own line, outside any code block, with "
    "nothing written after the last block")

_FENCE_MARKERS = ("```", "~~~")
# JSON's whitespace, and the only whitespace the gateway's leaked-call
# filter lets sit between and after recovered calls (gateway_middleware
# _WS). str.strip() with no argument removes far more (a no-break space,
# a form feed, U+2028, U+3000): JSON and that filter rule both treat those
# as text. A check that explains one of those two rules uses this, never a
# bare strip() (review round 8, conf2).
JSON_WHITESPACE = " \t\r\n"

# The meta key of a user turn made only of Manifold's notes from the inbox
# (a rollback note, a finished rollback's result): it is not the user's
# message, so it is never part of current_request (review round 3, conf14).
INBOX_NOTE_KEY = "inbox_note"

# A lone UTF-16 surrogate (U+D800-U+DFFF): what JSON's "\ud83d" decodes to
# when its other half is missing, or what a file name that is not UTF-8
# decodes to. UTF-8 cannot encode it, so sqlite cannot store it and an HTTP
# client cannot send it: one in a model's reply or a call's arguments used
# to fail the run (review round 3, conf10).
_SURROGATE = re.compile("[\ud800-\udfff]")

# Python's surrogateescape (how git's file names and other workspace bytes
# are decoded) turns each byte 0x80-0xFF that is not part of valid UTF-8
# into one of these code points: U+DC80 + (byte - 0x80).
_ESCAPED_BYTE_FIRST, _ESCAPED_BYTE_LAST = 0xDC80, 0xDCFF

# -- what storage, strict JSON and UTF-8 can hold (review round 5) -----------
# SQLite's INTEGER is a signed 64-bit number; binding a larger int raises
# OverflowError.
SQLITE_MAX_INTEGER = 2**63 - 1
# No value is stored, published or served nested deeper than this. Python's
# JSON encoder and decoder and FastAPI's response encoder all recurse once
# (or more) per level, and each raised RecursionError somewhere on a few
# hundred levels (rounds 2, 3 and 5 each found one more place).
MAX_VALUE_DEPTH = 100
TOO_DEEP_SHOWN = f"[nested more than {MAX_VALUE_DEPTH} levels deep: not shown]"
# A value that must be kept EXACTLY (a tool call's arguments, a tool's
# schema) is refused when it nests deeper than this. Real arguments and
# schemas nest a dozen levels. The bound is lower than MAX_VALUE_DEPTH on
# purpose: an accepted value is later carried inside other values (an
# event, an approval card, the session view, the list of all schemas),
# and those few extra levels must never push it past the bound above,
# where part of it would be cut from what is shown or sent.
MAX_EXACT_DEPTH = 64
# A dict key that would otherwise be shown exactly like another key of the
# same dict is stored as this, with n counting up from 1 (_shown_entries).
SAME_KEY_SHOWN = "{shown} (another key is shown the same: {n})"

# What _held found in a value. The first three are also the reason given
# when a value that must be kept exactly is refused (unholdable()).
NOT_FINITE = ("a number that is NaN or Infinity (1e999 and other numbers too large "
              "for a float count as Infinity), which JSON cannot write")
HUGE_INTEGER = "an integer of more than 308 digits"
TOO_DEEP = f"values nested more than {MAX_EXACT_DEPTH} levels deep"
# Argument text nested so deep that Python's decoder stops reading it
# (about a thousand levels): what follows is unread, so the reason cannot
# say whether the text is valid JSON, and says so (loads_arguments).
TOO_DEEP_TO_READ = (f"values nested more than {MAX_EXACT_DEPTH} levels deep, too deep "
                    f"to read to the end, so whether the text is valid JSON is not known")
NOT_UNICODE = "text that is not valid Unicode"
UNWRITABLE_INTEGER = "an integer too long to write"
# For each thing storable_value shows differently from what it was given:
# the sentence that says so (shown_value).
_SHOWN_NOTES = {
    NOT_UNICODE: ("text that is not valid Unicode is shown with \\xNN (a byte that is "
                  "not UTF-8) or \\uXXXX (half of a character) in its place"),
    NOT_FINITE: "a number that is NaN or Infinity is shown as the text nan, inf or -inf",
    TOO_DEEP: f"values nested more than {MAX_VALUE_DEPTH} levels deep are not shown",
    UNWRITABLE_INTEGER: "an integer too long to write is described, not shown",
}


# ---------------------------------------------------------------------------
# small helpers over turn rows
# ---------------------------------------------------------------------------


def _meta(turn: dict) -> dict:
    meta = turn.get("meta")
    return meta if isinstance(meta, dict) else {}


def _calls(turn: dict) -> list[dict]:
    calls = turn.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, dict)]


def _ordered(turns) -> list[dict]:
    # Sorted, so a caller that hands rows over in another order still gets
    # the same bytes. sorted() is stable, which keeps equal steps in order.
    return sorted(turns, key=lambda turn: turn["step_index"])


def reported_count(value) -> int | None:
    """A count somebody actually reported, or None: an int (a bool is not a
    count) from 0 to SQLite's largest INTEGER.

    Token counts, context windows and step numbers come from a model
    server or a stored row. One past 2**63-1 is not a count anybody can
    use: sqlite raised OverflowError binding it, which failed the run as an
    "internal error", and dividing by it overflowed in the session view
    (review round 5, conf11). It reads as "not reported", like any other
    value that is not a count, and the caller estimates and says so."""
    if (isinstance(value, int) and not isinstance(value, bool)
            and 0 <= value <= SQLITE_MAX_INTEGER):
        return value
    return None


_count = reported_count


def completion_count(value, *, generated: bool) -> int | None:
    """A reply's reported completion count, or None ("not reported": the
    caller estimates the reply and says so).

    `generated` is whether the reply holds anything: content, reasoning or
    a tool call. A reply that holds something cost tokens, so a count of 0
    for it is a server that did not count, not a count. Believed, it left
    the whole reply out of the fit check before the next request, and a
    request went out past the context window marked exact (review round 7,
    conf4; round 6 made a prompt count of 0 "not reported" the same way).
    0 stays a count for a reply that holds nothing."""
    count = reported_count(value)
    if count == 0 and generated:
        return None
    return count


def has_lone_surrogate(text: str) -> bool:
    """True when `text` holds a code point UTF-8 cannot encode.

    Cheap on the common case, because tool outputs reach 8 MB: an ASCII
    string is known to be ASCII without reading it (str.isascii), and any
    other is checked by encoding it in C. A regular expression over 8 MB
    takes about 160 ms and holds the GIL throughout, which stalls the event
    loop even from a worker thread (review round 3, conf12)."""
    if not isinstance(text, str) or not text or text.isascii():
        return False          # None, a number from a decoded row, or ASCII
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _join_pairs(text: str) -> str:
    """Two halves of one character that arrived as two separate escapes
    (a model server that split "\\ud83d\\ude00" across two stream chunks)
    are joined back into that character; only halves with no partner are
    left as they are."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


def storable_text(text):
    """Text made storable (sqlite) and sendable (an HTTP body): each lone
    surrogate becomes U+FFFD, the standard "could not be represented"
    character. Everything else is kept as it is. None stays None.

    For what a MODEL wrote (its reply, its reasoning, its summary, a server's
    error message): half an emoji is not a character anyone can read."""
    if not has_lone_surrogate(text):
        return text
    return _SURROGATE.sub("\ufffd", _join_pairs(text))


def _shown(match: re.Match) -> str:
    code = ord(match.group())
    if _ESCAPED_BYTE_FIRST <= code <= _ESCAPED_BYTE_LAST:
        return f"\\x{code - 0xDC00:02x}"       # the byte that was not UTF-8
    return f"\\u{code:04x}"                     # the escape a model wrote


def display_text(text):
    """Text made storable and sendable, keeping what could not be decoded
    visible (review round 4, conf9). None stays None.

    A byte that was not UTF-8 (decoded by surrogateescape: a file name git
    printed) is shown as that byte, written "\\xe9"; any other lone
    surrogate as the escape it came from, written "\\ud83d". So two Latin-1
    names, "caf" + byte E9 and "caf" + byte E8, stay two names
    ("caf\\xe9.txt", "caf\\xe8.txt"), where U+FFFD would show both the same.

    What this does NOT promise (review round 5, conf14): the result cannot
    be told from text that already held those characters. A file really
    named with a backslash, "x", "e", "9" shows the same as the byte. No
    rule that leaves ordinary text alone can avoid that, and this one must
    leave ordinary text alone: it is the last line of defense over whole
    tool outputs, messages and events, and it runs again on every request
    (build_messages), so it has to return what it is given the second time.
    Doubling the backslashes of any text that holds one stray byte would
    change every "\\n" in a file a tool printed. Where a NAME is listed as a
    name, use display_name: that one is exact.

    For what comes from the workspace, a tool, a config file or an
    exception, and as the runtime's last line of defense for every value it
    stores or publishes."""
    if not has_lone_surrogate(text):
        return text
    return _SURROGATE.sub(_shown, _join_pairs(text))


# A name is shown quoted when it holds any of these: a backslash or a double
# quote (the two characters the quoting itself uses), a control character
# or a Unicode line break (one would start a new line in a list of names),
# or a lone surrogate.
_NAME_NEEDS_QUOTES = re.compile('[\\\\"\x00-\x1f\x7f\x85\u2028\u2029\ud800-\udfff]')
_NAME_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}


def _name_escape(match: re.Match) -> str:
    char = match.group()
    if char in _NAME_ESCAPES:
        return _NAME_ESCAPES[char]
    code = ord(char)
    if code < 0x80:
        return f"\\x{code:02x}"                  # a control character
    if _ESCAPED_BYTE_FIRST <= code <= _ESCAPED_BYTE_LAST:
        return f"\\x{code - 0xDC00:02x}"         # a byte that was not UTF-8 (80-ff)
    return f"\\u{code:04x}"                      # a line break, or a lone surrogate


def display_name(name):
    """A file name as it is LISTED (the reminder's changed files, checkpoint
    and rollback file lists, the files on an approval card), written so
    that two different names never look the same (review round 5, conf14).

    Git's own way of listing an unusual name, which models and people know
    from `git status`: the name goes in double quotes, with a backslash
    written "\\\\", a double quote "\\"", a control character "\\n" or "\\x07",
    and a byte that was not UTF-8 "\\xe9". Every other name (nearly all of
    them) is returned unchanged, and such a name never starts with a double
    quote, so the two forms cannot be mixed up: a file really named
    caf\\xe9.txt is listed "caf\\\\xe9.txt", the Latin-1 one "caf\\xe9.txt".

    Every lone surrogate is written on its own, never joined with a
    neighbour into one character first (display_text does that for text a
    model streamed): joined, two halves next to each other would be listed
    exactly like the real character.

    Apply it ONCE, where the name is put into a list for display. It is
    not for whole texts and not a safety net: quoting a quoted name quotes
    it again. Anything that is not a str is returned as it is."""
    if not isinstance(name, str) or not _NAME_NEEDS_QUOTES.search(name):
        return name
    return '"' + _NAME_NEEDS_QUOTES.sub(_name_escape, name) + '"'


# One escape display_name writes: \xNN, \uNNNN, or a backslash and one
# character (\\, \", \n, \t, \r).
_LISTED_ESCAPE = re.compile(r"\\(?:x([0-9a-f]{2})|u([0-9a-f]{4})|(.))", re.DOTALL)
_LISTED_UNESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}


def _listed_unescape(match: re.Match) -> str:
    byte, code, char = match.groups()
    if byte is not None:
        value = int(byte, 16)
        # Below 0x80 a control character; from 0x80 a byte that was not
        # UTF-8, which surrogateescape decodes to U+DC80..U+DCFF.
        return chr(value if value < 0x80 else 0xDC00 + value)
    if code is not None:
        return chr(int(code, 16))
    return _LISTED_UNESCAPES.get(char, match.group())


def _listed_name(line: str) -> str:
    """The name display_name listed as `line`; `line` itself when it is not
    something display_name wrote.

    The decoded name is accepted only when display_name gives back exactly
    `line`, so quoting the result again always reproduces the same line:
    that is what keeps a list that is read back and written again (the
    compaction summary's "Files touched") the same at every compaction
    (review round 6, conf6). Anything else (a list an older build wrote,
    text a model put there) is kept as it is: it is then quoted once and
    from the next compaction on it does not change either."""
    if len(line) < 2 or not (line.startswith('"') and line.endswith('"')):
        return line
    name = _LISTED_ESCAPE.sub(_listed_unescape, line[1:-1])
    return name if display_name(name) == line else line


# The smallest integer with more than HUGE_INTEGER_DIGITS digits. Below it
# every integer converts to a float (the float limit is about 1.8e308).
HUGE_INTEGER_DIGITS = 308
_HUGE_INTEGER_FROM = 10 ** HUGE_INTEGER_DIGITS


def _leaf(value, found: set):
    """One value that is not a dict or a list, made holdable (_held)."""
    if isinstance(value, str):
        shown = display_text(value)
        if shown != value:
            found.add(NOT_UNICODE)
        return shown
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        # NaN or an infinity. JSON has no such number, and no number may
        # stand in for it (0 or null would be a different answer): it is
        # shown as the text "nan", "inf" or "-inf".
        found.add(NOT_FINITE)
        return repr(value)
    if isinstance(value, int):
        if not -_HUGE_INTEGER_FROM < value < _HUGE_INTEGER_FROM:
            # More than 308 digits. JSON text can carry it, but past about
            # 1.8e308 nothing can compute with it: comparing it with a
            # float, math.isfinite and float() all raise OverflowError.
            # The rule is the digit count, not that float limit, so it can
            # be stated exactly and checked on the text before Python
            # converts it (loads_arguments).
            found.add(HUGE_INTEGER)
            try:
                str(value)
            except ValueError:
                # Python refuses to write an int of more than 4300 digits,
                # so json.dumps would raise on it too.
                found.add(UNWRITABLE_INTEGER)
                return f"[an integer of {value.bit_length()} bits: too long to write]"
        return value
    return value                # not something JSON produces: the caller's business


def _shown_entries(source: dict, found: set):
    """(key as it will be stored, item) for each entry of a dict. A key is
    shown like any other string. If that makes it equal to another key of
    the same dict, it is stored as SAME_KEY_SHOWN with the next free
    number, so neither entry is lost.

    Linear in the size of the dict, whatever the keys (review round 6,
    conf4). Round 5 grew the suffix one step at a time from the previous
    candidate, so the k-th colliding key walked all k earlier ones and
    ended k suffixes long: 131 KB of a model's arguments stalled the event
    loop 32 s and 135 KB of usage was stored as 67 MB. Now:
    - every candidate is built from the shown key itself, never from an
      earlier candidate, so a stored key is at most one suffix long;
    - the number for each shown key only counts up (`next_number`), so a
      candidate is never tried twice. A candidate is skipped only when a
      key of this dict (or one already shown) is exactly that text, and
      the number at the end makes each such text the candidate of one
      shown key and one number only, so each key of the dict causes at
      most one skip in all."""
    taken: set = set()
    next_number: dict[str, int] = {}
    for key, item in source.items():
        shown = key
        if isinstance(key, str):        # JSON keys always are
            shown = display_text(key)
            if shown != key:
                found.add(NOT_UNICODE)
                if shown in source or shown in taken:
                    base = shown
                    number = next_number.get(base, 1)
                    shown = SAME_KEY_SHOWN.format(shown=base, n=number)
                    while shown in source or shown in taken:
                        number += 1
                        shown = SAME_KEY_SHOWN.format(shown=base, n=number)
                    next_number[base] = number + 1
                taken.add(shown)
        yield shown, item


def _held(value, max_depth: int = MAX_VALUE_DEPTH) -> tuple[object, set]:
    """(a copy of `value` that sqlite, strict JSON and UTF-8 can hold, what
    was found in the original that they cannot: the constants above).

    The ONE rule for a value that comes from outside (a model, its server,
    an MCP server, the workspace, git) or is about to be stored, published
    or served. Review rounds 3 to 5 each found one more thing such a value
    can hold that a later json.dumps, sqlite write or HTTP response refuses:
    - a lone surrogate in a string or a key: shown (display_text);
    - NaN or an infinity: shown as text (_leaf);
    - nesting deeper than `max_depth`: the part below is replaced by
      TOO_DEEP_SHOWN;
    - an int of more than 308 digits: kept while JSON can still write it,
      else replaced by a note (_leaf). (An int that is merely past 64 bits
      is fine in JSON text; what sqlite binds as INTEGER goes through
      reported_count instead.)
    Tuples come back as lists, as JSON would make them.

    It never raises and never recurses, whatever the depth or size: the
    containers still being copied are kept on an explicit stack. (The
    recursive version of round 4 failed a run on valid JSON nested 500
    deep: review round 5, conf10.)"""
    found: set = set()
    if not isinstance(value, (dict, list, tuple)):
        return _leaf(value, found), found

    def entries(container):
        if isinstance(container, dict):
            return _shown_entries(container, found)
        return ((None, item) for item in container)

    root: dict | list = {} if isinstance(value, dict) else []
    # Each entry: (the entries of one container not copied yet, its copy).
    stack = [(entries(value), root)]
    while stack:
        remaining, copy = stack[-1]
        for key, item in remaining:
            if not isinstance(item, (dict, list, tuple)):
                item = _leaf(item, found)
            elif len(stack) >= max_depth:
                found.add(TOO_DEEP)
                item = TOO_DEEP_SHOWN
            else:
                child: dict | list = {} if isinstance(item, dict) else []
                stack.append((entries(item), child))
                item = child
            if isinstance(copy, dict):
                copy[key] = item
            else:
                copy.append(item)
            if stack[-1][1] is not copy:
                break               # a container was opened: copy it first
        else:
            stack.pop()             # this container is finished
    return root, found


def storable_value(value):
    """A decoded JSON value (dicts, lists, strings, numbers) as sqlite,
    strict JSON (allow_nan=False) and UTF-8 can hold it: see _held for what
    becomes what. Never raises. For event data, tool result data, usage,
    approval previews, checkpoint file lists, the session view and list,
    and the request messages. A value that is already holdable comes back
    equal to itself, so applying this twice changes nothing."""
    return _held(value)[0]


def shown_value(value) -> tuple[object, list[str]]:
    """(storable_value(value), one sentence for each kind of thing in it
    that is shown differently from what it was; [] when nothing is).

    For a place where a person decides on what they read (an approval
    card): text made storable cannot be told from text that was always
    like that (see display_text), so the card says when that happened."""
    shown, found = _held(value)
    return shown, [note for kind, note in _SHOWN_NOTES.items() if kind in found]


def unholdable(value, max_depth: int = MAX_EXACT_DEPTH) -> str | None:
    """Why `value` cannot be stored and sent EXACTLY as it is, or None.

    For values that must not be altered: a tool call's arguments (showing
    NaN as text, or cutting a deep branch, would change what the tool is
    asked to do) and an MCP tool's schema (it is sent with every request).
    Such a value is refused instead: the call gets an "invalid arguments"
    result and does not run, the tool is skipped. A lone surrogate is not a
    reason: arguments keep it as its JSON escape (escape_surrogates)."""
    found = _held(value, max_depth)[1]
    if NOT_FINITE in found:
        return NOT_FINITE
    if HUGE_INTEGER in found:
        return HUGE_INTEGER
    if TOO_DEEP in found:
        return f"values nested more than {max_depth} levels deep"
    return None


class UnholdableArguments(ValueError):
    """Argument text that is JSON by its grammar but holds a value that
    cannot be kept exactly (unholdable), or text nested too deep to read
    (TOO_DEEP_TO_READ). str() of it is the reason."""


def loads_arguments(text: str):
    """A tool call's argument text as a JSON value. Raises ValueError when
    it is not JSON, and UnholdableArguments (a ValueError) when it is JSON
    by its grammar but holds NaN, an infinity, an integer of more than 308
    digits or nesting deeper than MAX_EXACT_DEPTH; or, the one case where
    validity cannot be told, nesting too deep for the decoder to read.

    The ONE parser for arguments (the run, the replayed copy and the
    fallback rendering all use it), so a call is either handled with
    exactly the value the model wrote or refused as invalid arguments,
    never run with a stand-in. Python's own json.loads accepts NaN and
    Infinity and reads 1e999 as infinity; such a value passed every tool
    that takes free-form arguments (an MCP tool, run_job's parameters) and
    then made the approvals list, the session view and the event feed
    answer 500 (review round 5, conf9 / conf21).

    Validity comes first. The hooks below only NOTE what they find and
    return a placeholder; the reason is raised after the decoder has read
    the whole text. A syntax error anywhere therefore always wins, so
    broken text is "not valid JSON" whatever it holds. The hooks used to
    raise while the decoder was still scanning, which told the model a
    number was the only problem with text that was also broken (review
    round 7, conf3)."""
    found: set[str] = set()

    def constant(token: str):
        found.add(NOT_FINITE)                   # NaN, Infinity, -Infinity
        return None

    def number(text: str):
        value = float(text)
        if math.isfinite(value):
            return value
        found.add(NOT_FINITE)                   # 1e999 reads as infinity
        return None

    def integer(text: str):
        # Counted BEFORE Python converts it: Python refuses an integer of
        # more than 4,300 digits with a plain ValueError, which read as
        # "not JSON" (review round 6, conf12). JSON writes no leading
        # zeros, so the count is the integer's size.
        if len(text.lstrip("-")) > HUGE_INTEGER_DIGITS:
            found.add(HUGE_INTEGER)
            return None
        return int(text)

    from app.safe_json import safe_json_loads

    try:
        value = safe_json_loads(text, parse_constant=constant, parse_float=number,
                                parse_int=integer)
    except RecursionError as exc:
        # The decoder stopped part way, about a thousand levels down, so
        # whether the rest is valid JSON is not known. The reason says
        # exactly that; it claims neither "not JSON" nor "JSON".
        raise UnholdableArguments(TOO_DEEP_TO_READ) from exc
    # Valid JSON from here on. The placeholders are never used: any find
    # is raised, in the order unholdable() gives its reasons.
    for reason in (NOT_FINITE, HUGE_INTEGER):
        if reason in found:
            raise UnholdableArguments(reason)
    reason = unholdable(value)
    if reason is not None:
        raise UnholdableArguments(reason)
    return value


def arguments_refusal(text) -> str | None:
    """Why argument text that IS JSON by its grammar is still refused
    (the reason, for the model), or None: for text that is fine, for valid
    JSON that is not an object (the caller words that one), and for text
    that is simply not JSON (the registry words that one itself). Text too
    deep to read gets TOO_DEEP_TO_READ, which says validity is not known."""
    if not isinstance(text, str) or not text:
        return None
    try:
        loads_arguments(text)
    except UnholdableArguments as exc:
        return str(exc)
    except ValueError:
        return None
    return None


def escape_surrogates(text):
    """JSON text (tool-call arguments) made storable and sendable WITHOUT
    changing its value: each lone surrogate becomes the six-character JSON
    escape (backslash, u, four hex digits) it was decoded from. Inside a
    JSON string that decodes back to the same value, so a call is handled
    exactly as the model wrote it. None stays None."""
    if not has_lone_surrogate(text):
        return text
    return _SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def canonical_json(value) -> str:
    """The one JSON spelling used for hashing and for freezing tools_json."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _arguments_text(arguments) -> str:
    """A call's arguments as the JSON string the OpenAI shape carries."""
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    return escape_surrogates(json.dumps(arguments, ensure_ascii=False, sort_keys=True))


def _arguments_value(arguments):
    """A call's arguments as a JSON value (the fallback replay form). Text
    that does not parse is kept as the string it was: nothing is invented."""
    if isinstance(arguments, str):
        try:
            # The same strict parser the run uses: text the call was refused
            # for (NaN, 1e999, absurdly deep nesting) is replayed as the
            # text it was, never as a value json.dumps then cannot write.
            return loads_arguments(arguments)
        except ValueError:
            return arguments
    if arguments is None:
        return {}
    return arguments


def _one_line(text, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."


def _first_line(text) -> str:
    for line in str(text or "").split("\n"):
        if line.strip():
            return line.strip()
    return ""


def _result_positions(turns: list[dict], index: int) -> dict[str, int]:
    """Where the tool turns answering the calls of the assistant turn at
    `index` are: tool turns after it, up to the next assistant turn, keyed
    by call id. Ids are matched only inside that span because some servers
    reuse ids like "call_0" at every step."""
    wanted = {call.get("id") for call in _calls(turns[index])}
    found: dict[str, int] = {}
    for position in range(index + 1, len(turns)):
        later = turns[position]
        if later.get("role") == "assistant":
            break
        call_id = later.get("tool_call_id")
        if later.get("role") == "tool" and call_id in wanted \
                and call_id not in found:
            found[call_id] = position
    return found


def _results_for(turns: list[dict], index: int) -> dict[str, dict]:
    """The tool turns answering the assistant turn at `index`, by call id."""
    return {call_id: turns[position] for call_id, position
            in _result_positions(turns, index).items()}


# ---------------------------------------------------------------------------
# reminders
# ---------------------------------------------------------------------------


def render_reminder(text: str) -> str:
    """The reminder block as the model sees it, after a blank line that
    with_reminder() puts in front of it."""
    return f"{REMINDER_OPEN}\n{text}\n{REMINDER_CLOSE}"


def without_reminders(text: str) -> str:
    """A model's reply without the reminder blocks it copied or made up at
    its start and its end. One inside the reply is left: it is quoted there."""
    while (start := text.lstrip()).startswith(REMINDER_OPEN) and REMINDER_CLOSE in start:
        text = start[start.index(REMINDER_CLOSE) + len(REMINDER_CLOSE):].lstrip()
    while (end := text.rstrip()).endswith(REMINDER_CLOSE) and REMINDER_OPEN in end:
        text = end[:end.rindex(REMINDER_OPEN)].rstrip()
    return text


def with_reminder(content: str, reminder: str | None) -> str:
    """content + "\\n\\n<harness_status>\\n" + reminder +
    "\\n</harness_status>" (DESIGN 4.3), or content unchanged."""
    if not reminder:
        return content
    return content + "\n\n" + render_reminder(reminder)


def needs_reminder(turns) -> bool:
    """True when the newest turn is a user, tool or compaction turn that
    has no reminder yet. The runtime then stores one in its meta BEFORE
    building the request, so it is part of that request and every later
    one, unchanged."""
    if not turns:
        return False
    newest = max(turns, key=lambda turn: turn["step_index"])
    return (newest.get("role") in ("user", "tool", "compaction")
            and not _meta(newest).get("reminder"))


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render_tool_call_text(call: dict) -> str:
    """One fallback-mode call as text: the same <tool_call> form the model
    is told to write, with sorted keys so it is the same bytes every time."""
    body = json.dumps({"name": call.get("name") or "",
                       "arguments": _arguments_value(call.get("arguments"))},
                      ensure_ascii=False, sort_keys=True)
    # A lone surrogate in a decoded argument goes back to its escape, so
    # the request can be sent (conf10); a no-op for every other text.
    return f"{TOOL_CALL_OPEN}{escape_surrogates(body)}{TOOL_CALL_CLOSE}"


def render_tool_result_text(turn: dict) -> str:
    """One tool result as fallback-mode text."""
    name = html.escape(turn.get("tool_name") or "", quote=True)
    call_id = html.escape(turn.get("tool_call_id") or "", quote=True)
    return (f'<tool_result name="{name}" id="{call_id}">\n'
            f'{turn.get("content") or ""}\n</tool_result>')


def render_turn(turn: dict, *, tool_mode: str, replay_reasoning: bool) -> dict:
    """One turn row as one chat message (before adjacent user messages are
    merged). tool_mode is the session's: "native" or "fallback"."""
    role = turn.get("role")
    fallback = tool_mode == "fallback"
    reminder = _meta(turn).get("reminder")
    if role == "assistant":
        calls = _calls(turn)
        # Some chat templates refuse a reply with nothing in it (Phase 387).
        content = turn.get("content") or ("" if calls else NO_ANSWER)
        if fallback:
            # The request carries no `tools`, so a `tool_calls` field would
            # be dropped or rewritten by the chat template. The model must
            # see its calls in the exact text protocol it is asked to use.
            message = {"role": "assistant", "content": content + "".join(
                "\n" + render_tool_call_text(call) for call in calls)}
        else:
            message = {"role": "assistant", "content": content}
            if calls:
                message["tool_calls"] = [
                    {"id": call.get("id") or "", "type": "function",
                     "function": {"name": call.get("name") or "",
                                  "arguments": _arguments_text(
                                      call.get("arguments"))}}
                    for call in calls]
                extras = _meta(turn).get("call_extras") or {}
                for sent in message["tool_calls"]:
                    if extras.get(sent["id"]):
                        sent["extra_content"] = extras[sent["id"]]
        reasoning = turn.get("reasoning_content")
        if replay_reasoning and isinstance(reasoning, str) and reasoning:
            message["reasoning_content"] = reasoning
        return message
    if role == "tool":
        if fallback:
            # Reminder after </tool_result>, so it never reads as tool output.
            return {"role": "user", "content": with_reminder(
                render_tool_result_text(turn), reminder)}
        return {"role": "tool", "tool_call_id": turn.get("tool_call_id") or "",
                "content": with_reminder(turn.get("content") or "", reminder)}
    if role in ("user", "compaction"):
        # A compaction turn's content is already the whole
        # <compaction_summary> block (compaction_turn_content).
        return {"role": "user",
                "content": with_reminder(turn.get("content") or "", reminder)}
    raise ValueError(f"turn at step {turn.get('step_index')} has unknown "
                     f"role {role!r}")


def merge_adjacent_user_messages(messages: list[dict]) -> list[dict]:
    """Join runs of user-role messages into one (DESIGN 20.10). Gemma and
    Mistral chat templates reject two user messages in a row. The join is
    deterministic, so it does not disturb the prefix."""
    merged: list[dict] = []
    for message in messages:
        if (merged and message.get("role") == "user"
                and merged[-1].get("role") == "user"):
            merged[-1] = {"role": "user", "content": merged[-1]["content"]
                          + USER_MERGE_SEPARATOR + message["content"]}
        else:
            merged.append(dict(message))
    return merged


def active_turns(turns) -> list[dict]:
    """From the latest compaction turn (inclusive) to the end, or all turns
    when there was no compaction. Older rows stay in the database (the
    history is append-only); the model no longer sees them."""
    ordered = _ordered(turns)
    for index in range(len(ordered) - 1, -1, -1):
        if ordered[index].get("role") == "compaction":
            return ordered[index:]
    return ordered


def build_messages(session: dict, turns, *,
                   replay_reasoning: bool) -> list[dict]:
    """The request `messages` for this session.

    messages[0] is the frozen system prompt exactly as stored. The rest is
    the active turns rendered in step order, with adjacent user messages
    merged. Native or fallback rendering follows session["tool_mode"].
    """
    tool_mode = session.get("tool_mode") or "native"
    active = active_turns(turns)
    summary_through = _summary_through(active)
    rendered = []
    for turn in active:
        if is_repeated_request(turn, summary_through):
            turn = _as_repeated_request(turn)
        rendered.append(render_turn(turn, tool_mode=tool_mode,
                                    replay_reasoning=replay_reasoning))
    messages = ([{"role": "system", "content": session["system_prompt"]}]
                + merge_adjacent_user_messages(rendered))
    # Every request must be sendable (httpx encodes UTF-8). The runtime
    # stores only storable text, so for its rows this changes nothing; a row
    # an older build stored with a lone surrogate (a reminder naming a file
    # that is not UTF-8, review round 4 conf9) would otherwise fail every
    # request of the session. Deterministic, so the prefix rule holds, and
    # such a row was never sent, so no cached prefix changes.
    return storable_value(messages)


def _summary_through(active: list[dict]) -> int | None:
    """The last step the active summary covers, or None (no summary, or
    one written before that was recorded)."""
    if active and active[0].get("role") == "compaction":
        return _count(_meta(active[0]).get("covers_through_step"))
    return None


def is_repeated_request(turn: dict, summary_through: int | None) -> bool:
    """True for a user message compaction copied after a summary that also
    covers LATER steps: plan_compaction kept it out of order because the
    model is still working on it. A user message copied as part of the
    ordinary kept tail came after everything the summary covers."""
    copied = _count(_meta(turn).get("copied_from_step"))
    return (turn.get("role") == "user" and copied is not None
            and summary_through is not None and copied < summary_through)


def _as_repeated_request(turn: dict) -> dict:
    """The repeated message as it is sent: REPEATED_REQUEST_NOTE, then the
    user's words unchanged. Its stored reminder is left out: it described
    the session when the original was the newest turn, and read after the
    summary it would be stale. Deterministic, so it renders the same bytes
    in every request of the epoch (the prefix rule)."""
    meta = {key: value for key, value in _meta(turn).items() if key != "reminder"}
    return {**turn, "meta": meta,
            "content": REPEATED_REQUEST_NOTE + "\n\n" + (turn.get("content") or "")}


def session_tools(session: dict) -> list[dict] | None:
    """The `tools` array to send: the frozen tools_json in native mode, or
    None when there is nothing to send. Fallback mode lists its tools in
    the system prompt; an empty registry sends no `tools` at all, because
    OpenAI-style servers reject an empty array (DESIGN 20.10)."""
    if session.get("tool_mode") == "fallback":
        return None
    tools = json.loads(session.get("tools_json") or "[]")
    return tools or None


def max_tokens_for_call(max_output_tokens: int, context_window: int | None,
                        context_tokens: int) -> int:
    """min(max_output_tokens, window - tokens - 256) when the window is
    known, never below 256 (DESIGN 11.3)."""
    if context_window is None:
        return max_output_tokens
    room = context_window - context_tokens - OUTPUT_HEADROOM_TOKENS
    return max(MIN_OUTPUT_TOKENS, min(max_output_tokens, room))


def request_payload(session: dict, messages: list[dict], *,
                    max_tokens: int) -> dict:
    """The chat payload: messages, max_tokens, temperature when the session
    set one, and tools with tool_choice "auto" only when there are tools."""
    payload: dict = {"messages": messages, "max_tokens": max_tokens}
    if session.get("temperature") is not None:
        payload["temperature"] = session["temperature"]
    tools = session_tools(session)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def message_hash(message: dict) -> str:
    # surrogatepass: a hash only measures, and must never raise (round 4).
    return hashlib.sha256(
        canonical_json(message).encode("utf-8", "surrogatepass")).hexdigest()


def prefix_hashes(messages: list[dict]) -> list[str]:
    """sha256 of each message's canonical JSON, for tests and for the
    turn_started event."""
    return [message_hash(message) for message in messages]


# ---------------------------------------------------------------------------
# token accounting
# ---------------------------------------------------------------------------


def estimate_tokens_text(text) -> int:
    """ceil(UTF-8 bytes / ESTIMATE_BYTES_PER_TOKEN), the gateway's own
    constant. An estimate: callers label it one.

    surrogatepass: this only MEASURES, so a lone surrogate (3 bytes, like
    any other character of its range) must never make it raise. A summary
    holding one used to fail the run here (review round 4, conf12)."""
    return estimate_tokens_bytes(len((text or "").encode("utf-8", "surrogatepass")))


def estimate_tokens_bytes(size: int) -> int:
    """estimate_tokens_text of a text `size` UTF-8 bytes long, for a caller
    that adds up a stream's size as it reads instead of keeping the text."""
    return math.ceil(max(0, size) / ESTIMATE_BYTES_PER_TOKEN)


def turn_tokens(turn: dict, *, tool_mode: str = "native",
                replay_reasoning: bool = True) -> int:
    """Estimated tokens of one turn as rendered (one message's framing
    included). The default estimate for plan_compaction."""
    return estimate_tokens({"messages": [render_turn(
        turn, tool_mode=tool_mode, replay_reasoning=replay_reasoning)]})


def context_tokens(session: dict, turns, *,
                   last_completion_tokens: int | None,
                   last_call_through_step: int | None,
                   replay_reasoning: bool = True) -> tuple[int, bool]:
    """(tokens, exact) the next request will hold.

    The server's own number is used only when it describes the CURRENT
    prefix: session["last_prompt_tokens"] was reported and
    session["last_call_epoch"] equals session["prefix_epoch"]. Then the
    count is that prompt, plus the reply (its reported completion tokens,
    else an estimate; a 0 for a reply that holds anything is no count, see
    completion_count), plus an estimate of every turn added since. After a
    compaction the epochs differ and the old number describes a history
    that is no longer sent, so the whole request is estimated instead
    (DESIGN 20.7).

    exact is True only when nothing was estimated. replay_reasoning
    defaults to True, which over-counts when reasoning is not replayed:
    the safe side for "will this fit".
    """
    tool_mode = session.get("tool_mode") or "native"
    # A stored 0 is not a count (see truncation_suspected): estimate.
    reported = _count(session.get("last_prompt_tokens")) or None
    epoch = session.get("last_call_epoch")
    same_epoch = epoch is not None and epoch == session.get("prefix_epoch")
    if reported is not None and same_epoch \
            and isinstance(last_call_through_step, int):
        newer = [turn for turn in active_turns(turns)
                 if turn["step_index"] > last_call_through_step]
        total = reported
        completion = None
        if newer and newer[0].get("role") == "assistant":
            reply = newer[0]
            # A 0 for a stored reply that holds text or calls is not a count
            # (completion_count): the reply is estimated with the newer turns.
            holds = bool(reply.get("content") or reply.get("reasoning_content")
                         or reply.get("tool_calls"))
            completion = completion_count(last_completion_tokens, generated=holds)
        if completion is not None:
            # The reply to the last call: the server counted it.
            total += completion
            newer = newer[1:]
        if not newer:
            return total, True
        total += estimate_tokens({"messages": [
            render_turn(turn, tool_mode=tool_mode,
                        replay_reasoning=replay_reasoning)
            for turn in newer]})
        return total, False
    payload: dict = {"messages": build_messages(
        session, turns, replay_reasoning=replay_reasoning)}
    tools = session_tools(session)
    if tools:
        payload["tools"] = tools
    return estimate_tokens(payload), False


def should_compact(tokens: int, context_window: int | None,
                   threshold: float) -> bool:
    """tokens >= threshold * context_window. Never True for an unknown
    window: the runtime passes the effective window (the config default
    when the server did not say)."""
    if context_window is None or context_window <= 0:
        return False
    return tokens >= threshold * context_window


def truncation_suspected(reported_prompt_tokens: int | None,
                         estimated_prompt_tokens: int) -> bool:
    """True when the server reported far fewer prompt tokens than were sent
    (below TRUNCATION_RATIO of the estimate): it cut the prompt silently.
    The runtime applies this only when the window is a config default.

    A reported 0 is never a truncation: no server answers from an empty
    prompt, so 0 means it did not count, and storing it as the window
    (review round 6, conf5) recorded an observation nobody made."""
    reported = _count(reported_prompt_tokens)
    if not reported:
        return False
    return reported < TRUNCATION_RATIO * estimated_prompt_tokens


# ---------------------------------------------------------------------------
# compaction planning
# ---------------------------------------------------------------------------


def _group_ends(turns: list[dict]) -> dict[int, int]:
    """For each assistant turn with tool calls (by index), the index of its
    last result. A call with no result yet, on the newest assistant turn,
    keeps the group open to the end: its result has not been written."""
    ends: dict[int, int] = {}
    last_assistant = max((i for i, turn in enumerate(turns)
                          if turn.get("role") == "assistant"), default=-1)
    for index, turn in enumerate(turns):
        if turn.get("role") != "assistant" or not _calls(turn):
            continue
        positions = _result_positions(turns, index)
        end = max(positions.values(), default=index)
        all_answered = all(call.get("id") in positions
                           for call in _calls(turn))
        if not all_answered and index == last_assistant:
            end = len(turns) - 1
        ends[index] = end
    return ends


def _tail_starts(turns: list[dict]) -> list[int]:
    """Every index a kept tail may start at: a user or assistant turn with
    no tool group open across it, plus len(turns) (an empty tail)."""
    ends = _group_ends(turns)
    starts: list[int] = []
    reach = -1                  # furthest index an earlier group spans to
    for index, turn in enumerate(turns):
        if index >= 1 and index > reach \
                and turn.get("role") in ("user", "assistant"):
            starts.append(index)
        reach = max(reach, ends.get(index, -1))
    starts.append(len(turns))
    return starts


def pending_start(turns: list[dict]) -> int:
    """The index where the turns the model has not answered yet begin, or
    len(turns) when there are none (the newest turn is a finished reply).

    Those turns are what the next request asks the model to respond to:
    - every user message after its newest reply (the instruction, plus any
      steering that arrived with it);
    - when that reply made tool calls, the reply itself and its results
      (the results answer it, and the model reads them next);
    - when that reply was interrupted, or Manifold wrote a note about it
      (a resume note, a tool-call repair message: meta.synthetic), the
      reply itself, because the note only makes sense next to it.
    With no reply at all, everything but an earlier summary is pending.
    """
    replies = [i for i, turn in enumerate(turns) if turn.get("role") == "assistant"]
    if not replies:
        return next((i for i, turn in enumerate(turns)
                     if turn.get("role") != "compaction"), len(turns))
    last = replies[-1]
    reply = turns[last]
    notes_about_it = any(turn.get("role") == "user" and _meta(turn).get("synthetic")
                         for turn in turns[last + 1:])
    if _calls(reply) or _meta(reply).get("interrupted") or notes_about_it:
        return last
    return last + 1


def _last_finished_answer(turns: list[dict]) -> int:
    """The index of the model's newest finished answer, or -1: an
    assistant turn with no tool calls, not interrupted, and not followed
    by a note Manifold wrote about it (a fallback-mode reply whose call
    could not be parsed gets a repair note, and the work goes on)."""
    for index in range(len(turns) - 1, -1, -1):
        turn = turns[index]
        if (turn.get("role") != "assistant" or _calls(turn)
                or _meta(turn).get("interrupted")):
            continue
        following = turns[index + 1] if index + 1 < len(turns) else None
        if (following is not None and following.get("role") == "user"
                and _meta(following).get("synthetic")):
            continue
        return index
    return -1


def _users_own(turn: dict) -> bool:
    """A user-role turn holding the USER's words: not a note Manifold wrote
    (meta.synthetic: a resume note, a repair message; meta.inbox_note: a
    take of only inbox notes, such as a rollback note)."""
    meta = _meta(turn)
    return (turn.get("role") == "user" and not meta.get("synthetic")
            and not meta.get(INBOX_NOTE_KEY))


def current_request(turns: list[dict]) -> list[int]:
    """The indexes (into `turns`, the active turns in order) of the user's
    own messages the model is still working on: every user message after
    its newest finished answer, steering included. A note Manifold wrote
    is not the user's (_users_own): pinned in its place, it pushed the
    user's real instruction into the summary (review round 3, conf14)."""
    after = _last_finished_answer(turns)
    return [index for index in range(after + 1, len(turns))
            if _users_own(turns[index])]


def plan_compaction(turns, *, keep_recent: int,
                    max_tail_tokens: int | None = None,
                    estimate: Callable[[dict], int] | None = None):
    """Split the active turns into (to_summarize, kept), or None when
    there is nothing worth summarizing.

    The kept tail starts at a coherent boundary: a user turn, or an
    assistant turn whose tool results are all in the tail. An assistant
    tool_calls turn is never split from its results. The tail first holds
    at least keep_recent turns; then, when max_tail_tokens is given, it is
    shrunk from its oldest end, boundary by boundary, until its estimate
    fits. A previous compaction turn is always in to_summarize, so its
    summary is folded into the new one.

    The turns the model is about to answer (pending_start) are ALWAYS in
    the tail, word for word, whatever keep_recent and the budget say: a
    summary of the instruction it is about to act on, or a 300-character
    cut of it, is not that instruction (review finding conf10). If they
    alone do not fit the window, the run loop pauses with
    context_exhausted; that is the honest outcome, a silent paraphrase is
    not. The tail is empty only when nothing is pending.

    The user's CURRENT REQUEST (current_request: every message of theirs
    since the model's last finished answer, steering included) is kept
    word for word too, even when the tail starts after it, which is the
    normal shape of a long tool loop (review finding conf14). Such a
    message is put at the front of `kept`, ahead of the tail, and is ALSO
    in to_summarize, so the summarizer still sees it and the range the
    summary covers stays whole. build_messages sends it after the summary
    behind REPEATED_REQUEST_NOTE. Under a token budget it counts against
    the budget like a tail turn, and outranks the older tool groups of the
    tail (they are shrunk away first). It never outranks the pending turns:
    when the request does not fit next to them, its oldest messages are
    left to the summary first. The same happens, oldest message first,
    when keeping it would leave nothing else to summarize (only it, an
    earlier summary and the pending turns are there). A message left to
    the summary is kept only by the summarizer prompt (copy every
    constraint word for word) and the fallback digest's head and tail of
    the newest message.

    estimate(turn) -> tokens defaults to turn_tokens. A runtime that will
    re-spill a large kept tool turn in the copy should pass an estimate
    that counts the spilled form.
    """
    active = active_turns(turns)
    if not active:
        return None
    estimate = estimate or turn_tokens
    starts = _tail_starts(active)
    total = len(active)
    # The latest coherent boundary at or before the pending turns: the tail
    # may never start after it. (0 when the very first turn is pending: the
    # whole history is then the tail and there is nothing to summarize.)
    floor = max((index for index in starts if index <= pending_start(active)),
                default=0)
    by_count = [index for index in starts if total - index >= keep_recent]
    by_count_start = min(by_count[-1] if by_count else 0, floor)

    def fit(request: list[int]) -> tuple[int, list[int]]:
        """(tail start, the request's indexes kept ahead of the tail)."""
        if max_tail_tokens is None:
            return by_count_start, [i for i in request if i < by_count_start]
        return _fit_tail_and_request(
            active, starts, start=by_count_start, floor=floor, request=request,
            budget=max_tail_tokens, estimate=estimate)

    # When keeping the whole request would leave nothing else to summarize
    # (it, an earlier summary and the pending turns are all there is), the
    # context still has to shrink somewhere: its oldest message goes to the
    # summary, then the next, as before conf14, rather than every such
    # compaction becoming a pause.
    request = current_request(active)
    for dropped in range(len(request) + 1):
        start, pinned = fit(request[dropped:])
        if not pinned or _shrinks(active[:start], pinned):
            break
    to_summarize = active[:start]
    if not _shrinks(to_summarize, pinned):
        # Nothing, or only the previous summary: summarizing again would
        # not shrink anything.
        return None
    kept = [active[index] for index in pinned] + active[start:]
    return to_summarize, kept


def _shrinks(to_summarize: list[dict], pinned: list[int]) -> bool:
    """True when to_summarize holds something besides an earlier summary
    and the request messages that are kept anyway (`pinned`, indexes into
    the same list)."""
    return any(turn.get("role") != "compaction" and index not in pinned
               for index, turn in enumerate(to_summarize))


def _fit_tail_and_request(active: list[dict], starts: list[int], *, start: int,
                          floor: int, request: list[int], budget: int,
                          estimate: Callable[[dict], int]) -> tuple[int, list[int]]:
    """(tail start, indexes of the request's messages kept ahead of the
    tail) under the token budget, for plan_compaction.

    First try to keep the whole request: shrink the tail from its oldest
    end (never past `floor`) until tail + request fit. If they do not fit
    even then, give up the request's OLDEST message and try again, and so
    on; with none of it left, this is the plain tail fit (the pending turns
    are kept even over the budget, as plan_compaction says)."""
    costs = [estimate(turn) for turn in active]
    note = estimate_tokens_text(REPEATED_REQUEST_NOTE)

    def cost(at: int, keep: list[int]) -> int:
        # A request message before the tail start is sent behind the note;
        # one at or after it is part of the tail already.
        return (sum(costs[at:])
                + sum(costs[index] + note for index in keep if index < at))

    def shrink(keep: list[int]) -> int:
        at = start
        while at < floor and cost(at, keep) > budget:
            at = next(index for index in starts if index > at)
        return at

    for dropped in range(len(request)):
        keep = request[dropped:]
        at = shrink(keep)
        if cost(at, keep) <= budget:
            return at, [index for index in keep if index < at]
    # None of the request fits next to the pending turns (or there is no
    # request): the plain tail fit.
    return shrink([]), []


def tail_token_budget(session: dict, effective_window: int, *,
                      summary_tokens: int) -> int:
    """max_tail_tokens for plan_compaction (DESIGN 20.7): the system
    prompt, the tools, the summary and the kept tail together fit in half
    of the window.

    summary_tokens is the summarizing call's max_tokens. The summary is
    reserved the smaller of that and SUMMARY_RESERVE_FRACTION of the window
    (see the constant for why not the whole cap)."""
    used = estimate_tokens_text(session.get("system_prompt"))
    if session_tools(session):
        used += estimate_tokens_text(session.get("tools_json"))
    reserve = min(summary_tokens,
                  int(SUMMARY_RESERVE_FRACTION * effective_window))
    return max(0, int(COMPACTION_TAIL_FRACTION * effective_window)
               - used - reserve)


def compaction_range(to_summarize: list[dict]) -> tuple[int, int]:
    """(from_step, through_step) the new summary covers. When the range
    starts with an earlier summary, it reaches back to what that one
    covered."""
    first = to_summarize[0]
    start = first["step_index"]
    if first.get("role") == "compaction":
        earlier = _count(_meta(first).get("covers_from_step"))
        if earlier is not None:
            start = earlier
    return start, to_summarize[-1]["step_index"]


def _files_from_compaction(content: str) -> list[str]:
    """The "## Files touched" list of a block compaction_turn_content
    wrote, as the real names. The last such section wins (it is the one
    Manifold wrote).

    Each line was written with display_name, so it is read back with
    _listed_name: carried forward as the listed text, the next compaction
    quoted it again, and a name holding a double quote or a backslash
    doubled in length at every compaction and was listed twice after the
    file was written again (review round 6, conf6)."""
    files: list[str] = []
    inside = False
    for line in (content or "").split("\n"):
        if line.strip() == "## Files touched":
            inside, files = True, []
            continue
        if inside:
            if line.startswith("## ") or line.startswith(COMPACTION_CLOSE):
                inside = False
            elif line.startswith("- "):
                files.append(_listed_name(line[2:]))
    return files


def active_files(turns, *, cap: int = ACTIVE_FILES_CAP) -> list[str]:
    """The files edit_file and write_file changed in these turns, in the
    order first seen. Deterministic, so the summary's "Files touched" never
    depends on what a model remembered.

    Only calls whose result says ok are counted: a failed or denied edit
    touched nothing. An earlier summary in the range carries its own list
    forward. Above `cap` paths, the most recently touched are kept (in
    first-seen order): they are the ones the work is still about.
    """
    ordered = _ordered(turns)
    touches: list[str] = []      # every touch, oldest first
    for index, turn in enumerate(ordered):
        role = turn.get("role")
        if role == "compaction":
            touches.extend(_files_from_compaction(turn.get("content") or ""))
        elif role == "assistant":
            results = _results_for(ordered, index)
            for call in _calls(turn):
                if call.get("name") not in FILE_WRITE_TOOLS:
                    continue
                result = results.get(call.get("id"))
                if result is None or _meta(result).get("ok") is not True:
                    continue
                args = _arguments_value(call.get("arguments"))
                path = args.get("path") if isinstance(args, dict) else None
                if isinstance(path, str) and path.strip():
                    touches.append(posixpath.normpath(path.strip()))
    first_seen = list(dict.fromkeys(touches))
    if len(first_seen) > cap:
        last_touch = {path: position for position, path in enumerate(touches)}
        newest = set(sorted(first_seen, key=last_touch.__getitem__)[-cap:])
        first_seen = [path for path in first_seen if path in newest]
    return first_seen


def _drop_section(text: str, heading: str) -> str:
    """text without the "## <heading>" section (up to the next "## ")."""
    out: list[str] = []
    skipping = False
    for line in text.split("\n"):
        if line.startswith("## "):
            skipping = line[3:].strip().lower() == heading.lower()
        if not skipping:
            out.append(line)
    return "\n".join(out)


def compaction_turn_content(summary_text: str, active_files: list[str],
                            covered: tuple[int, int]) -> str:
    """The <compaction_summary> block stored as the compaction turn.

    The model wrote the five sections; "Files touched" is always the
    deterministic list, so any list the model wrote is removed first.
    """
    start, end = covered
    body = _drop_section((summary_text or "").strip(), "Files touched")
    # A closing tag inside the text would end the block early for anything
    # that parses it.
    body = body.replace(COMPACTION_CLOSE, "&lt;/compaction_summary&gt;").strip()
    body = display_text(body)       # storable whatever the digest was built from
    if active_files:
        # A path is the model's own argument: listed the way git lists an
        # unusual name, so a newline in it cannot start a new list line and
        # a lone surrogate (an escape the model wrote) can be stored
        # (review round 4, same class as conf12; round 5, conf14).
        files = "\n".join("- " + display_name(path) for path in active_files)
    else:
        files = "(none recorded)"
    return (f'{COMPACTION_OPEN} covers_steps="{start}-{end}">\n'
            f"{body}\n## Files touched\n{files}\n{COMPACTION_CLOSE}")


def summary_from_reply(content, finish_reason) -> str | None:
    """The summary text of the summarizer's reply, or None when it FAILED
    (DESIGN 20.7): cut off (finish_reason "length"), no content (a
    reasoning model that spent every token thinking), or nothing left
    after the <think> block is removed. None means use fallback_summary.

    The text is storable: a lone surrogate (a server's unpaired escape)
    becomes U+FFFD, as in any other reply. It used to fail the run when
    the compaction turn was measured and stored (review round 4, conf12)."""
    if finish_reason == "length" or not isinstance(content, str):
        return None
    text = storable_text(answer_only(content).strip())
    return text or None


def _summary_inner(content: str) -> str:
    """An earlier summary without its tags and its Files touched list."""
    lines = (content or "").strip().split("\n")
    if lines and lines[0].startswith(COMPACTION_OPEN):
        lines = lines[1:]
    if lines and lines[-1].strip() == COMPACTION_CLOSE:
        lines = lines[:-1]
    return _drop_section("\n".join(lines), "Files touched").strip()


_FALLBACK_EARLIER_CAP = 12000
_FALLBACK_REQUESTS_HEAD = 5
_FALLBACK_REQUESTS_TAIL = 15
# Characters of each user message the digest shows (whitespace collapsed).
# The newest one gets more room: it is the request the work was most
# recently about.
_FALLBACK_REQUEST_CHARS = 300
_FALLBACK_NEWEST_REQUEST_CHARS = 4000
_FALLBACK_TOOL_LINES = 60
_FALLBACK_PROBLEMS = 20
_FALLBACK_LAST_TEXT = 1500


def _request_line(step: int, content, limit: int) -> str:
    """One user message as a digest line: whole when it fits `limit`,
    otherwise its head and its tail around a notice that says how much is
    missing. Never a silent cut: the model must know it holds a fragment
    (review finding conf10). The tail is kept because instructions often
    end with their constraints."""
    flat = " ".join(str(content or "").split())
    if len(flat) <= limit:
        return f"- [step {step}] {flat}"
    head = limit // 2
    tail = limit - head
    cut = len(flat) - head - tail
    return (f"- [step {step}] {flat[:head]} [... {cut} characters of this "
            f"message are not in this digest ...] {flat[len(flat) - tail:]}")


def fallback_summary(turns) -> str:
    """A deterministic digest used when the summarizing call fails
    (summary_source "fallback"): the user requests, each tool call with its
    outcome on one line, and the last assistant text, under the same five
    headings. It says plainly that it was built mechanically, and says so
    wherever it cuts a user message."""
    ordered = _ordered(turns)
    # The long line goes to the newest message OF THE USER'S; a Manifold
    # note after it used to take the room and cut the user's instruction
    # to 300 characters (review round 3, conf14).
    newest_user = max((index for index, turn in enumerate(ordered)
                       if _users_own(turn)), default=None)
    requests: list[str] = []
    tool_lines: list[str] = []
    problems: list[str] = []
    earlier: tuple[int, str] | None = None
    last_text: tuple[int, str] | None = None
    for index, turn in enumerate(ordered):
        role, step = turn.get("role"), turn["step_index"]
        if role == "compaction":
            earlier = (step, _summary_inner(turn.get("content") or ""))
        elif role == "user":
            limit = (_FALLBACK_NEWEST_REQUEST_CHARS if index == newest_user
                     else _FALLBACK_REQUEST_CHARS)
            requests.append(_request_line(step, turn.get("content"), limit))
        elif role == "assistant":
            if (turn.get("content") or "").strip():
                last_text = (step, turn["content"].strip())
            results = _results_for(ordered, index)
            for call in _calls(turn):
                name = call.get("name") or "?"
                args = _one_line(_arguments_text(call.get("arguments")), 160)
                result = results.get(call.get("id"))
                first = _first_line(result.get("content")) if result else ""
                if result is None:
                    outcome = "no result recorded"
                elif _meta(result).get("ok") is True:
                    outcome = "ok"
                elif _meta(result).get("ok") is False:
                    outcome = f"failed: {_one_line(first, 120)}"
                    problems.append(f"- [step {step}] {name} failed: "
                                    f"{_one_line(first, 200)}")
                else:
                    # ok was not recorded: say so rather than guess.
                    outcome = ("outcome not recorded; result: "
                               f"{_one_line(first, 120)}")
                tool_lines.append(_one_line(
                    f"- [step {step}] {name} {args} -> {outcome}", 300))

    head, tail = _FALLBACK_REQUESTS_HEAD, _FALLBACK_REQUESTS_TAIL
    if len(requests) > head + tail:
        skipped = len(requests) - head - tail
        requests = (requests[:head]
                    + [f"- ({skipped} more user messages not listed)"]
                    + requests[-tail:])
    if len(tool_lines) > _FALLBACK_TOOL_LINES:
        skipped = len(tool_lines) - _FALLBACK_TOOL_LINES
        tool_lines = ([f"- ({skipped} earlier tool calls not listed)"]
                      + tool_lines[-_FALLBACK_TOOL_LINES:])
    if len(problems) > _FALLBACK_PROBLEMS:
        skipped = len(problems) - _FALLBACK_PROBLEMS
        problems = ([f"- ({skipped} earlier failures not listed)"]
                    + problems[-_FALLBACK_PROBLEMS:])

    parts = ["## Goal",
             "This digest was built mechanically because the summarizing "
             "model call failed; nothing in it was interpreted."]
    if requests:
        parts.append("User messages in the summarized steps, oldest first:")
        parts.extend(requests)
    else:
        parts.append("No user messages in the summarized steps.")
    parts.append("## Decisions and facts established")
    if earlier is not None:
        text = "\n".join(("#" + line) if line.startswith("## ") else line
                         for line in earlier[1].split("\n"))
        if len(text) > _FALLBACK_EARLIER_CAP:
            cut = len(text) - _FALLBACK_EARLIER_CAP
            text = (text[:_FALLBACK_EARLIER_CAP]
                    + f"\n[... {cut} more characters of the earlier "
                    "summary not shown]")
        parts.append(f"Carried forward from the earlier summary "
                     f"(step {earlier[0]}):")
        parts.append(text or "(it was empty)")
    else:
        parts.append("Not extracted by this digest.")
    parts.append("## Work done")
    if tool_lines:
        parts.append("Tool calls, oldest first:")
        parts.extend(tool_lines)
    else:
        parts.append("No tool calls in the summarized steps.")
    parts.append("## Current plan / next steps")
    if last_text is not None:
        text = last_text[1]
        if len(text) > _FALLBACK_LAST_TEXT:
            text = (text[:_FALLBACK_LAST_TEXT]
                    + f"\n[... {len(text) - _FALLBACK_LAST_TEXT} more characters "
                    "of this message are not in this digest]")
        parts.append(f"The last assistant message in the summarized steps "
                     f"(step {last_text[0]}):")
        parts.append(text)
    else:
        parts.append("No assistant message in the summarized steps.")
    parts.append("## Open problems")
    if problems:
        parts.append("Failed tool calls:")
        parts.extend(problems)
    else:
        parts.append("No failed tool calls in the summarized steps. Other "
                     "open problems were not extracted by this digest.")
    return "\n".join(parts)


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return (text[:limit]
            + f"\n[... {len(text) - limit} more characters not shown]")


def render_transcript_for_summary(turns, cap_per_tool: int = 2000,
                                  max_chars: int | None = None) -> str:
    """The turns to summarize as plain text for the summarizer's user
    message. Tool results and tool-call arguments are each cut to
    cap_per_tool characters; reminders and reasoning are left out (they
    are bookkeeping and scratch work, not facts). With max_chars, a longer
    transcript keeps its head and tail around an omission notice."""
    blocks: list[str] = []
    for turn in _ordered(turns):
        role, step = turn.get("role"), turn["step_index"]
        content = turn.get("content") or ""
        if role == "user":
            blocks.append(f"[step {step}] USER\n{content}")
        elif role == "compaction":
            blocks.append(f"[step {step}] EARLIER SUMMARY\n{content}")
        elif role == "assistant":
            lines = [f"[step {step}] ASSISTANT", content or "(no text)"]
            for call in _calls(turn):
                lines.append(
                    f"Tool call {call.get('name') or '?'} "
                    f"(id {call.get('id') or '?'}): "
                    f"{_cap(_arguments_text(call.get('arguments')), cap_per_tool)}")
            blocks.append("\n".join(lines))
        elif role == "tool":
            ok = _meta(turn).get("ok")
            state = "ok" if ok is True else "failed" if ok is False \
                else "outcome not recorded"
            blocks.append(
                f"[step {step}] TOOL RESULT {turn.get('tool_name') or '?'} "
                f"(id {turn.get('tool_call_id') or '?'}, {state})\n"
                f"{_cap(content, cap_per_tool)}")
    text = "\n\n".join(blocks)
    if max_chars is not None and len(text) > max_chars:
        half = max(0, max_chars // 2)
        cut = len(text) - 2 * half
        text = (text[:half] + f"\n\n[... {cut} characters of the transcript "
                "omitted here ...]\n\n" + text[len(text) - half:])
    # It is sent to the summarizer: it must be sendable (round 4).
    return display_text(text)


# ---------------------------------------------------------------------------
# tool-output spill
# ---------------------------------------------------------------------------


def split_lines(text: str) -> list[str]:
    """Lines as the spill pointer counts them: split on "\\n", and a final
    newline does not start another line ("a\\nb\\n" is 2 lines). read_file
    must count @scratch lines the same way for the pointer to be exact."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _cap_line(line: str) -> str:
    line = line.rstrip("\r")
    if len(line) <= SPILL_LINE_CAP:
        return line
    return line[:SPILL_LINE_CAP] + LINE_TRUNCATED_MARKER


def wrap_long_lines(text: str, width: int = SPILL_WRAP_CHARS) -> tuple[str, int]:
    """(text with every line longer than `width` characters split into
    lines of at most `width`, how many lines were split).

    Lines are split on "\\n" only, as split_lines counts them. A line's
    final "\\r" (a CRLF ending) stays on its last piece, where read_file
    drops it before measuring, so it never becomes a line of its own.
    Everything else, a final newline included, is kept as it was."""
    out: list[str] = []
    wrapped = 0
    for line in text.split("\n"):
        body, ending = (line[:-1], "\r") if line.endswith("\r") else (line, "")
        if len(body) <= width:
            out.append(line)
            continue
        wrapped += 1
        pieces = [body[i:i + width] for i in range(0, len(body), width)]
        pieces[-1] += ending
        out.extend(pieces)
    return "\n".join(out), wrapped


def spill_pointer(name: str, total_lines: int, shown_head: int, *,
                  wrapped: int = 0, readable_lines: int | None = None) -> str:
    """The exact read_file pointer after a spilled excerpt.

    wrapped: how many long lines spill() split in the saved copy (said, so
    the model knows those line breaks are not in the output itself).
    readable_lines: set when the saved copy is larger than read_file loads
    (SCRATCH_READ_CAP_BYTES); the pointer then says which lines it can
    reach instead of promising the whole output."""
    if total_lines <= 0:
        return f"Full output (0 lines) saved as @scratch/{name}."
    start = shown_head + 1 if total_lines > shown_head else 1
    end = min(total_lines, start + SPILL_POINTER_SPAN - 1)
    layout = ""
    if wrapped:
        layout = (f"; lines longer than {SPILL_WRAP_CHARS} characters are "
                  f"split there into {SPILL_WRAP_CHARS}-character lines "
                  f"({wrapped} split), so read_file shows each line in full")
    text = (f"Full output ({total_lines} lines) saved as @scratch/{name}"
            f"{layout}. "
            f'Read more with read_file(path="@scratch/{name}", '
            f"start_line={start}, end_line={end}).")
    if readable_lines is not None:
        megabytes = SCRATCH_READ_CAP_BYTES // (1024 * 1024)
        text += (f" read_file reads only the first {megabytes} MB of a file: "
                 f"lines 1-{readable_lines} of this one; the lines after "
                 "that are saved but cannot be read with it.")
    return text


def spill(text: str, *, threshold_bytes: int, threshold_tokens: int,
          head_lines: int, tail_lines: int,
          write: Callable[[str], str]) -> tuple[str, str | None]:
    """(in_context_text, scratch_name or None).

    Output within both thresholds stays as it is. Larger output is handed
    to write(text) -> scratch_name (the caller's I/O) and replaced by its
    first head_lines and last tail_lines lines, each cut to 400 characters,
    the total line and byte counts, and an exact pointer:

        Full output (N lines) saved as @scratch/<name>. Read more with
        read_file(path="@scratch/<name>", start_line=<head+1>,
        end_line=<min(N, head+200)>).

    If those lines together are still larger than threshold_bytes (very
    long lines), fewer are shown, and the pointer starts after the lines
    actually shown, so it stays exact.

    The saved copy is laid out for read_file, the only way the model can
    read it back: a line longer than SPILL_WRAP_CHARS is split into lines
    of that width (wrap_long_lines), because read_file shows at most that
    much of a line. Output with no such line is saved byte for byte. Line
    numbers, the excerpt and the pointer all count the saved copy, and the
    pointer says when lines were split, or when the copy is larger than
    read_file can load.
    """
    # surrogatepass: measuring must never raise on a lone surrogate (conf10).
    size = len(text.encode("utf-8", "surrogatepass"))
    if size <= threshold_bytes and estimate_tokens_text(text) <= threshold_tokens:
        return text, None
    saved, wrapped = wrap_long_lines(text)
    name = write(saved)
    lines = split_lines(saved)
    total = len(lines)
    readable_lines = None
    saved_bytes = saved.encode("utf-8", "surrogatepass")
    if len(saved_bytes) > SCRATCH_READ_CAP_BYTES:
        # read_file shows the whole lines inside the first
        # SCRATCH_READ_CAP_BYTES it loads; a line cut by the cap is dropped.
        readable_lines = max(1, saved_bytes[:SCRATCH_READ_CAP_BYTES].count(b"\n"))
    # When lines were split, "N lines" describes the saved copy, not the
    # output: say which is which.
    counts = (f"{size} bytes, saved as {total} lines" if wrapped
              else f"{total} lines, {size} bytes")
    parts, shown_head = _excerpt_parts(lines, counts, threshold_bytes=threshold_bytes,
                                       head_lines=head_lines, tail_lines=tail_lines)
    parts.append(spill_pointer(name, total, shown_head, wrapped=wrapped,
                               readable_lines=readable_lines))
    return "\n".join(parts), name


def _excerpt_parts(lines: list[str], counts: str, *, threshold_bytes: int,
                   head_lines: int, tail_lines: int) -> tuple[list[str], int]:
    """(excerpt lines, how many head lines they show) of a large output:
    its head and tail lines, each cut to SPILL_LINE_CAP characters, around
    a line saying how much is not shown. Fewer lines are shown while they
    together are still larger than threshold_bytes (very long lines)."""
    total = len(lines)
    head, tail = max(0, head_lines), max(0, tail_lines)

    def excerpt(h: int, t: int) -> tuple[list[str], list[str]]:
        if total <= h + t:
            return [_cap_line(line) for line in lines], []
        return ([_cap_line(line) for line in lines[:h]],
                [_cap_line(line) for line in lines[total - t:]] if t else [])

    shown_head, shown_tail = excerpt(head, tail)
    while (len("\n".join(shown_head + shown_tail).encode("utf-8", "surrogatepass"))
           > threshold_bytes and head + tail > 2):
        head = max(1 if head_lines > 0 else 0, head // 2)
        tail = max(1 if tail_lines > 0 else 0, tail // 2)
        shown_head, shown_tail = excerpt(head, tail)

    if shown_tail or total > len(shown_head):
        omitted = total - len(shown_head) - len(shown_tail)
        middle = (f"[... {omitted} lines not shown; the full output is "
                  f"{counts} ...]")
        parts = shown_head + [middle] + shown_tail
    else:
        parts = shown_head + [
            f"[the full output is {counts}; lines over "
            f"{SPILL_LINE_CAP} characters are cut here]"]
    return parts, len(shown_head)


def unsaved_excerpt(text: str, *, threshold_bytes: int, head_lines: int,
                    tail_lines: int, reason: str) -> str:
    """What the model sees of a large output that spill() could not save
    to scratch (its write failed: a full disk, an unwritable scratch dir).
    The same head and tail lines, and instead of a pointer, a note that the
    rest is not saved anywhere and why. A finished call keeps its real
    result this way; the write failing used to fail the whole run, and
    label a call that had finished "whether it ran is unknown" (review
    round 4, conf13)."""
    size = len(text.encode("utf-8", "surrogatepass"))
    lines = split_lines(text)
    parts, _ = _excerpt_parts(lines, f"{len(lines)} lines, {size} bytes",
                              threshold_bytes=threshold_bytes, head_lines=head_lines,
                              tail_lines=tail_lines)
    parts.append(f"The full output could not be saved to scratch ({reason}), so what "
                 f"is not shown here cannot be read back. Run the tool again with a "
                 f"narrower request (fewer lines, a filter) to see more of it.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# fallback-mode repair
# ---------------------------------------------------------------------------


def _fenced_spans(content: str) -> list[tuple[int, int]]:
    """Character ranges inside ``` or ~~~ fenced code blocks (the fence
    lines included). The same rule the leaked-call filter uses: a line
    whose text starts with a fence marker opens or closes a block."""
    spans: list[tuple[int, int]] = []
    offset = 0
    open_at: int | None = None
    for line in content.split("\n"):
        end = offset + len(line)
        if line.lstrip().startswith(_FENCE_MARKERS):
            if open_at is None:
                open_at = offset
            else:
                spans.append((open_at, end))
                open_at = None
        offset = end + 1
    if open_at is not None:
        spans.append((open_at, len(content)))
    return spans


def _tool_call_opens(content: str) -> list[tuple[int, bool]]:
    """Where each <tool_call> in the text starts, and whether it is inside
    a fenced code block. Linear: one pointer walks the fenced spans."""
    fenced = _fenced_spans(content)
    opens: list[tuple[int, bool]] = []
    span = 0
    start = content.find(TOOL_CALL_OPEN)
    while start >= 0:
        while span < len(fenced) and fenced[span][1] < start:
            span += 1
        inside = span < len(fenced) and fenced[span][0] <= start
        opens.append((start, inside))
        start = content.find(TOOL_CALL_OPEN, start + len(TOOL_CALL_OPEN))
    return opens


_CLOSING_TAG_ALONE = re.compile(r"(?m)^[ \t\r]*</think>[ \t\r]*$")


def unopened_thought(content: str) -> tuple[str | None, str]:
    """(thought, the rest) of a reply whose thought has only its closing tag:
    some models get the opening one in their prompt (DeepSeek R1, Qwen3.6), and
    a server without their reasoning parser leaves both in the text. The thought
    is None when there is none. The tag must stand alone on its line, outside a
    code block, as these models write it: a session can be about such tags."""
    fenced = None
    for tag in _CLOSING_TAG_ALONE.finditer(content):
        if "<think>" in content[:tag.start()]:
            break
        fenced = _fenced_spans(content) if fenced is None else fenced
        if not any(start <= tag.start() < end for start, end in fenced):
            return content[:tag.start()].strip(), content[tag.end():].lstrip()
    return None, content


def _has_tag_outside_fences(content) -> bool:
    """DESIGN 20.9's trigger: a <tool_call> outside a fenced code block."""
    # The `in` test first: every plain fallback answer is asked this, and
    # most hold no tag at all, so they skip the fence scan.
    return (isinstance(content, str) and TOOL_CALL_OPEN in content
            and any(not inside for _, inside in _tool_call_opens(content)))


def _call_problem(inner: str, declared: Mapping[str, dict]) -> str | None:
    """Why one block is not a complete call to a declared tool, or None
    when parse_leaked_call accepts it. Uses the gateway's own helpers, so
    the reason matches what the parser rejected."""
    if parse_leaked_call(inner, declared) is not None:
        return None
    obj, _, _ = repair_arguments(inner)
    example = '{"name": "<tool>", "arguments": {...}}'
    if obj is None:
        # No syntactic repair made the block one object. Say why, validity
        # first (loads_arguments): text that is not JSON is "invalid JSON"
        # whatever it holds; JSON refused for what it holds (the gateway's
        # parser refuses NaN, Infinity and 1e999 too) says which; and JSON
        # of another kind ([...], "text", null) was called "invalid JSON",
        # which it is not (review round 7, same class as conf3).
        #
        # The block is parsed exactly as written: the same text the gateway
        # read, and the same text native mode parses as arguments. json.loads
        # already skips JSON's own whitespace around the value. It was once
        # str.strip()ped first, which also removed a no-break space or a
        # form feed (not JSON whitespace), so text that is not JSON was
        # judged as if it were (review round 8, conf2).
        try:
            value = loads_arguments(inner)
        except UnholdableArguments as exc:
            return f"the call holds {exc}"
        except ValueError:
            return f"invalid JSON inside <tool_call>; expected {example}"
        if not isinstance(value, dict):
            return f"the <tool_call> block is JSON but not an object; expected {example}"
        # Not reached: an object loads_arguments takes, the gateway's _loads
        # takes too (it refuses nothing loads_arguments accepts), so
        # repair_arguments would have returned it. Said plainly rather
        # than guessed at, should either parser ever change.
        return "not a valid tool call"
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return 'missing field "name"'
    if name not in declared:
        available = ", ".join(sorted(declared)) or "none"
        # The name is quoted back: a lone surrogate the model wrote as an
        # escape is shown as that escape, so the repair note can be stored
        # (review round 4, conf11).
        return (f'unknown tool "{_one_line(display_text(name), 80)}"; available tools: '
                f"{available}")
    if "arguments" in obj:
        args = obj["arguments"]
    elif "parameters" in obj:
        args = obj["parameters"]
    else:
        args = {}
    if isinstance(args, str):
        args, _, _ = repair_arguments(args)
    if not isinstance(args, dict):
        return '"arguments" must be a JSON object'
    missing = missing_required(declared[name], args)
    if missing:
        return f"missing required field(s) for {name}: {', '.join(missing)}"
    return "not a valid tool call"


class _Block(NamedTuple):
    """One <tool_call> block as the gateway's leaked-call filter reads it."""
    start: int
    end: int | None        # just past its </tool_call>; None: never closed
    fenced: bool           # opens inside a fenced code block, to the gateway
    problem: str | None    # why it is not a call; None: none found, or not
                           # judged (after the first problem)
    follows_held: bool     # only JSON whitespace since a call the gateway
                           # holds (known only up to the first problem)


def _gateway_blocks(content: str, declared: Mapping[str, dict], *,
                    cut_off: bool = False) -> list[_Block]:
    """Every <tool_call> block of a fallback reply, where and how the
    gateway's leaked-call filter (gateway_middleware.LeakedToolCallFilter)
    reads it.

    A block runs from a <tool_call> to the next </tool_call>, wherever
    fences are; the next block starts only after it.

    Whether a block is fenced follows the gateway's own fence state. The
    filter follows fences only through text it passes on (its _track).
    While it holds calls it has accepted, their bodies are not passed on:
    they are passed on, and only then counted, when later text gives the
    calls back as text. So a block that follows a held call with only
    whitespace between is never fenced, even when a held call's body has a
    ``` line in it. Every other block sees the fence scan of all the text
    before it, because by then the gateway has passed all of it on. Scanning
    held bodies too made a ```json body "open" a code block over every later
    block (review round 10, conf0).

    Blocks are judged in order up to the first problem, and not after it:
    only the first problem is reported. So after it, no block is known to
    be held, and `fenced` is the plain fence scan. That differs from the
    gateway only after a call the gateway holds there, and that call is
    itself an unfenced block after the problem, so the numbering ("call N",
    or no number for a lone block) comes out the same either way.
    """
    opens = _tool_call_opens(content)
    outside = [start for start, inside in opens if not inside]
    blocks: list[_Block] = []
    position = 0             # the end of the block before
    holding = False          # the gateway is holding the block before as a call
    found = False            # a problem has been found
    for start, fenced in opens:
        if start < position:
            continue                     # inside the block before it
        close = content.find(TOOL_CALL_CLOSE, start + len(TOOL_CALL_OPEN))
        end = None if close < 0 else close + len(TOOL_CALL_CLOSE)
        # Only JSON whitespace since a held call: the gateway still holds it
        # (gateway_middleware._text), so it has tracked neither that call's
        # body nor this whitespace. Anything else gave the held calls back.
        follows_held = holding and not content[position:start].strip(JSON_WHITESPACE)
        holding = False
        if follows_held:
            fenced = False               # the held bodies are not counted yet
        problem = None
        if fenced:
            # An example, unless it runs on past its code block over a tag
            # written outside one: then it swallowed that call. The first
            # tag outside a fence after this one is past this code block,
            # so the block took it if it reaches it. Nothing is held here,
            # so the fence scan is the gateway's view of all of this text.
            later = bisect.bisect_right(outside, start)
            if later < len(outside) and (end is None or outside[later] < end):
                problem = TAG_OPEN_IN_CODE_BLOCK_REASON
        elif not found:
            problem = _block_problem(content, start, end, declared,
                                     follows_held=follows_held, cut_off=cut_off)
            holding = problem is None
        found = found or problem is not None
        blocks.append(_Block(start, end, fenced, problem, follows_held))
        if end is None:
            break
        position = end
    return blocks


def _block_problem(content: str, start: int, end: int | None,
                   declared: Mapping[str, dict], *, follows_held: bool,
                   cut_off: bool) -> str | None:
    """Why one block outside a code block is not a call, or None when the
    gateway takes it. follows_held: only JSON whitespace stands between it
    and a call the gateway is holding."""
    if end is None:
        if cut_off:
            return DROPPED_CALL_REASON
        return "the <tool_call> block is never closed with </tool_call>"
    problem = _call_problem(content[start + len(TOOL_CALL_OPEN): end - len(TOOL_CALL_CLOSE)],
                            declared)
    if problem:
        return problem
    if follows_held:
        # The gateway's line memory stopped at the start of the held calls,
        # where the line was blank (else it would not hold them): a call
        # right after a held call, even on the same line, starts its line
        # (review round 9, contested0). No search, so a thousand calls on
        # one line cost nothing extra.
        return None
    # Otherwise the gateway has tracked all of the text before the block,
    # so its line is everything since the last newline. That includes a
    # call it gave back as text on the same line: a no-break space after a
    # call releases it, and the next block is then not at a line start
    # (review round 10). The search runs back at most past one earlier
    # block on this line, and then this block has a problem and the walk
    # judges no more blocks, so the walk stays linear.
    line_start = content.rfind("\n", 0, start) + 1
    # A bare strip() on purpose: the gateway's filter tests a line start
    # with str.strip() too (_may_be_a_call), so this is its rule.
    if content[line_start:start].strip():
        return "the <tool_call> block must start on its own line"
    return None


def _cut_tag_start(content: str, declared: Mapping[str, dict]) -> int | None:
    """Where a <tool_call> tag cut in half by the token limit starts, or
    None when the reply does not end in one the gateway would have read as
    the start of a call.

    The gateway's leaked-call filter holds back the end of the text when it
    could be the start of the tag ("<", "<t", ... "<tool_call"): that is
    _partial_tag_suffix, the gateway's own helper, so the characters are
    exactly the ones it held. Cut at the token limit there, the reply was
    opening a call whenever the gateway would have read the finished tag
    as a call start (LeakedToolCallFilter._may_be_a_call): not in a code
    block, and at the start of its line or right after a call it holds.
    Anywhere else (an ordinary "<" after other text, a code block, inside
    a block that is still open) the ending is text, as before.

    The test runs on the reply with the tag finished, through the same
    walk as every other block, so fences, held calls and open blocks are
    read exactly as they are for a whole tag.
    """
    held = _partial_tag_suffix(content, TOOL_CALL_OPEN)
    if not held:
        return None
    start = len(content) - held
    finished = content[:start] + TOOL_CALL_OPEN
    last = _gateway_blocks(finished, declared, cut_off=True)[-1]
    if last.start != start or last.fenced:
        return None          # inside a block still open, or in a code block
    if last.follows_held:
        return start
    # The gateway's own line-start test: a bare strip() of the line so far.
    line_start = finished.rfind("\n", 0, start) + 1
    return None if finished[line_start:start].strip() else start


def fallback_repair_reason(content, declared_tools, *, cut_off: bool = False) -> str | None:
    """_walk_repair_reason, with one change: when the reply ends in a tag
    the token limit cut short, the walk reads it as the tag it was
    becoming, but whether it really was one is not known, so its cut-off
    reason says "may have been starting a tool call" (round 11)."""
    reason = _walk_repair_reason(content, declared_tools, cut_off=cut_off)
    if reason is None or not cut_off or not reason.endswith(DROPPED_CALL_REASON):
        return reason
    # The reply ends in part of an opening tag (the characters the gateway
    # itself holds back as a possible tag), not in an unclosed block.
    # Inside a block that was opened and never closed, the block itself is
    # what was cut off, for certain.
    held = _partial_tag_suffix(content, TOOL_CALL_OPEN)
    last_open = content.rfind(TOOL_CALL_OPEN)
    inside_open_block = last_open != -1 and content.rfind(TOOL_CALL_CLOSE) < last_open
    if held == 0 or inside_open_block:
        return reason
    hedged = PARTIAL_TAG_REASON.format(tail=content[-held:])
    return reason[: -len(DROPPED_CALL_REASON)] + hedged


def _walk_repair_reason(content, declared_tools, *, cut_off: bool = False) -> str | None:
    """Why a fallback-mode reply's <tool_call> could not be used, or None
    when the reply shows no malformed call (DESIGN 20.9).

    The blocks are read where and as the gateway's leaked-call filter reads
    them (_gateway_blocks): from a <tool_call> to the next </tool_call>,
    wherever fences are, the next block only after that, with the filter's
    own view of fences and line starts. A block that opens inside a fenced
    code block is an example and is skipped, unless it runs on past its
    code block over a <tool_call> written outside one: then it swallowed
    that call, and that is the reason. Each other block is checked in order and
    the first problem is the reason: a block that never closes, invalid
    JSON, a value the call cannot hold, JSON that is not an object, a
    missing name, an unknown tool, arguments that are not an object, a
    missing required field, a block that does not start its own line, and
    finally text after the calls. declared_tools is {name: parameters} or
    an OpenAI `tools` list. cut_off: the reply hit its token limit, so a
    block that never closes was cut off (DROPPED_CALL_REASON), and so was
    an opening tag the limit cut in half where the gateway would have read
    a call (_cut_tag_start).

    The runtime asks through unrecovered_call_reason, only when no call
    was recovered. A reply whose blocks are all well formed and correctly
    placed returns None here: nothing in the blocks is wrong.
    """
    if not isinstance(content, str):
        return None
    if not isinstance(declared_tools, Mapping):
        declared_tools = declared_tools_of(declared_tools)
    if cut_off:
        # A tag the token limit cut in half is read as the tag it was
        # becoming, where the gateway would have read it as a call: the
        # reply then gets exactly the answer it gets when cut just after
        # the tag (review round 11).
        cut = _cut_tag_start(content, declared_tools)
        if cut is not None:
            content = content[:cut] + TOOL_CALL_OPEN
    if TOOL_CALL_OPEN not in content:
        return None
    blocks = [block for block in _gateway_blocks(content, declared_tools, cut_off=cut_off)
              if not block.fenced or block.problem]
    for number, block in enumerate(blocks, 1):
        if block.problem:
            label = "" if len(blocks) == 1 else f"call {number}: "
            return label + block.problem
    if not blocks:
        return None                      # every tag is in a code block
    gaps = [content[blocks[i].end:blocks[i + 1].start]
            for i in range(len(blocks) - 1)]
    gaps.append(content[blocks[-1].end:])
    # The gateway's rule for what may follow a call: JSON_WHITESPACE only.
    # A gap holding a no-break space is text to it, and it gives the calls
    # back as text; strip() called that gap empty, so the model was told
    # nothing (review round 8, same class as conf2).
    if any(gap.strip(JSON_WHITESPACE) for gap in gaps):
        return ("text after the call: a reply that calls tools must end "
                "with its <tool_call> blocks, with nothing written after them")
    return None


def unrecovered_call_reason(content, declared_tools, *, cut_off: bool = False) -> str | None:
    """What to tell a fallback-mode model whose reply the gateway took NO
    call from (DESIGN 20.9). None only when the reply has no <tool_call>
    outside a fenced code block: a plain answer, or a fenced example. Cut
    at its token limit, an opening tag the limit cut in half counts as a
    <tool_call> where the gateway would have read it as a call start
    (_cut_tag_start).

    Otherwise the model is always told something true. The reason from the
    blocks when one is wrong; when none is, the gateway still took nothing,
    so: cut at the token limit, the middleware dropped the calls of the
    unfinished reply (TOKEN_LIMIT_REASON); otherwise the two parsers
    disagree somewhere and the honest general answer is given. A None here
    ended the run with an unrun call and a model never told (round 9).
    """
    reason = fallback_repair_reason(content, declared_tools, cut_off=cut_off)
    if reason is not None or not _has_tag_outside_fences(content):
        return reason
    # Cut at its token limit, the reply's calls were dropped whole or not;
    # every block reads as complete, so "cut off before the tool call was
    # complete" would be false here (review round 10, conf6).
    return TOKEN_LIMIT_REASON if cut_off else UNRECOVERED_CALL_REASON

# Public name for the runtime: DESIGN 20.9's repair trigger.
has_tag_outside_fences = _has_tag_outside_fences
