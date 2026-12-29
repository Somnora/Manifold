"""The pure half of the /v1 gateway (Phase 116): what a local model's output
goes through before an agent client can rely on it.

Open-weight models served by vLLM / SGLang / llama.cpp / Ollama speak the
OpenAI chat-completions dialect, with quirks a frontier API does not have:

    thinking left inline      "<think>...</think>answer" in `content`,
                              because no reasoning parser was configured
    a tool call left inline   "<tool_call>{...}</tool_call>" in `content`,
                              because the server's tool parser missed it
    sloppy tool arguments     a markdown fence around the JSON, a trailing
                              comma, an object where a string belongs

This module turns ONE upstream response (streamed or not) into a canonical
event stream that every protocol encoder reads:

    upstream SSE chunks --ChatStreamNormalizer--> StreamStart, ReasoningDelta,
        TextDelta, ToolCallEvent, Finish | StreamError
    upstream completion --normalize_completion--> CanonicalMessage

and re-encodes it as OpenAI chat (this file), Anthropic Messages
(gateway_anthropic.py) or OpenAI Responses (gateway_responses.py). The
non-streaming path runs the SAME state machines over the whole message, so
the two can never disagree.

The safety boundary of the repair, in one place (see DECISIONS.md):

    - Only SYNTAX is repaired: a whole-string markdown fence, trailing
      commas, a double-encoded string, an object sent where a JSON string
      belongs, an empty string for "no arguments". Nothing is guessed: no
      quote fixing, no closing of truncated JSON, no default values.
    - Text becomes a tool call only when it is a complete
      <tool_call>...</tool_call> block that parses, names a tool the REQUEST
      declared, carries an arguments object, and includes every field that
      tool's schema requires. Anything less stays text, byte for byte.
    - A missing field is never filled in. A call whose arguments cannot be
      parsed is passed on as the model wrote it (`parsed` is None) and the
      encoder decides: OpenAI carries the raw string, Anthropic refuses.

No I/O, no clocks, no randomness: ids that must be invented are derived
from a caller-supplied seed, so a test can pin every byte.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Mapping

# ---------------------------------------------------------------------------
# canonical types
# ---------------------------------------------------------------------------


# The largest count anything downstream can keep: SQLite's INTEGER is a
# signed 64-bit number.
_MAX_COUNT = 2**63 - 1


def _count(value) -> int | None:
    """A token count the upstream actually reported, or None. bool is an
    int in Python; a server that sent `true` did not send a count.

    Neither did one that sent a number past 2**63-1: no model produces
    that many tokens, and binding it to a SQLite column raises
    OverflowError (Phase 119 review round 5, conf11: one such count failed
    an agent-harness run as an "internal error"). It reads as "not
    reported", like every other value that is not a count. The server's
    own usage object is still passed on to a /v1 client as it came
    (raw_usage)."""
    if (isinstance(value, int) and not isinstance(value, bool)
            and 0 <= value <= _MAX_COUNT):
        return value
    return None


@dataclass(frozen=True)
class Usage:
    """What the model server said about tokens. Every field is the
    server's own number or None - never 0 for "it did not say"."""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None

    @classmethod
    def from_openai(cls, usage) -> "Usage":
        if not isinstance(usage, dict):
            return cls()
        prompt_details = usage.get("prompt_tokens_details")
        completion_details = usage.get("completion_tokens_details")
        return cls(
            prompt_tokens=_count(usage.get("prompt_tokens")),
            completion_tokens=_count(usage.get("completion_tokens")),
            cached_tokens=(_count(prompt_details.get("cached_tokens"))
                           if isinstance(prompt_details, dict) else None),
            reasoning_tokens=(
                _count(completion_details.get("reasoning_tokens"))
                if isinstance(completion_details, dict) else None),
        )


@dataclass(frozen=True)
class ToolCall:
    """One complete tool call.

    arguments is the JSON text handed to the client: the model's own bytes
    when they parsed as they were, the re-serialized object when a repair
    was needed, the raw text when nothing could be parsed (parsed is None).
    """
    index: int
    id: str
    name: str
    arguments: str
    parsed: dict | None
    repaired: bool = False     # a syntactic repair was applied
    leaked: bool = False       # recovered from <tool_call> text in content
    # What the server hung on the call for itself and wants back with it:
    # Gemini's signature (frontier.py). Handed on as it came.
    extra_content: dict | None = None


@dataclass(frozen=True)
class StreamStart:
    """First upstream chunk seen: the server's own id / model / created."""
    upstream_id: str | None
    model: str | None
    created: int | None


@dataclass(frozen=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallEvent:
    call: ToolCall


@dataclass(frozen=True)
class Finish:
    """The turn ended cleanly. finish_reason is OpenAI's vocabulary (stop |
    length | tool_calls | content_filter) or None when the server ended the
    stream with [DONE] and never gave one. stop_sequence is the stop string
    that matched, only when the server names it (vLLM's stop_reason,
    SGLang's matched_stop)."""
    finish_reason: str | None
    stop_sequence: str | None
    usage: Usage
    raw_usage: dict | None = None      # the server's usage object, verbatim


@dataclass(frozen=True)
class StreamError:
    message: str


@dataclass
class CanonicalMessage:
    """One assistant turn, whole."""
    reasoning: str | None
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    stop_sequence: str | None
    usage: Usage
    raw_usage: dict | None
    upstream_id: str | None
    model: str | None
    created: int | None
    repairs: int = 0


@dataclass(frozen=True)
class MiddlewareOptions:
    """What the middleware may do to one response.

    declared_tools: tool name -> its JSON-schema `parameters`, exactly as
    the request declared them. Leaked-call recovery needs it (a name that
    was not declared is never turned into a call) and is off when it is
    empty or tools_allowed is False (tool_choice "none").
    id_seed: makes invented tool-call ids unique per request without
    randomness in here; the caller passes its request id.
    """
    split_think: bool = True
    repair_tools: bool = True
    declared_tools: Mapping[str, dict] = field(default_factory=dict)
    tools_allowed: bool = True
    id_seed: str = ""

    @classmethod
    def raw(cls, id_seed: str = "") -> "MiddlewareOptions":
        """X-Manifold-Raw: 1 - translate the protocol, change nothing else."""
        return cls(split_think=False, repair_tools=False, id_seed=id_seed)

    @classmethod
    def for_chat_payload(cls, payload: dict, *, raw: bool = False,
                         id_seed: str = "") -> "MiddlewareOptions":
        if raw:
            return cls.raw(id_seed)
        return cls(
            declared_tools=declared_tools(payload.get("tools")),
            tools_allowed=payload.get("tool_choice") != "none",
            id_seed=id_seed,
        )


def declared_tools(tools) -> dict[str, dict]:
    """OpenAI `tools` -> {name: parameters schema}. Entries that are not
    function tools, or have no name, declare nothing."""
    out: dict[str, dict] = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if isinstance(name, str) and name:
            params = fn.get("parameters")
            out[name] = params if isinstance(params, dict) else {}
    return out


# ---------------------------------------------------------------------------
# tool-argument repair (syntax only)
# ---------------------------------------------------------------------------

_WS = " \t\r\n"


def _not_json(token: str):
    raise ValueError(f"{token} is not JSON")


def _finite_float(text: str) -> float:
    """A JSON number with a fraction or an exponent, as a float. One too
    large for a float (1e999) reads as infinity in Python: the same hazard
    as the Infinity token, written in valid JSON grammar (Phase 119 review
    round 5, conf9)."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text[:40]} is too large to be a JSON number")
    return value


def _loads(text: str):
    """json.loads, strictly: Python's parser also accepts NaN, Infinity and
    -Infinity, and reads a number such as 1e999 as infinity; no JSON
    consumer downstream can read those back. Raises ValueError for anything
    that is not JSON, and for JSON holding such a number."""
    from app.safe_json import safe_json_loads

    try:
        return safe_json_loads(text, parse_constant=_not_json, parse_float=_finite_float)
    except RecursionError as exc:
        raise ValueError("nested too deeply") from exc


def _loads_object(text: str) -> dict | None:
    try:
        value = _loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def strip_code_fence(text: str) -> str | None:
    """The inside of a markdown fence, when the WHOLE text is one fenced
    block (```json ... ```); None otherwise. A fence in the middle of other
    text is prose about JSON, not JSON."""
    body = text.strip()
    if len(body) < 6 or not body.startswith("```") or not body.endswith("```"):
        return None
    inner = body[3:-3]
    if "```" in inner:
        return None
    # Drop the info string ("json") on the opening line, if any.
    first_line, newline, rest = inner.partition("\n")
    if newline and all(c.isalnum() or c in "_-+." for c in first_line.strip()):
        inner = rest
    return inner.strip()


def strip_trailing_commas(text: str) -> str:
    """Remove commas that sit directly before a closing } or ] (whitespace
    between them allowed), outside of string literals. Everything else is
    returned untouched."""
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)
    for i, ch in enumerate(text):
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in _WS:
                j += 1
            if j < n and text[j] in "}]":
                continue            # a trailing comma: drop it
        out.append(ch)
    return "".join(out)


def repair_arguments(raw) -> tuple[dict | None, str, bool]:
    """(parsed, text, repaired) for one tool call's arguments.

    parsed is the arguments as a JSON object, or None when no SYNTACTIC
    repair makes them one. text is what to hand the client: the original
    string when it parsed untouched, the re-serialized object after a
    repair, the original again when nothing worked.
    """
    if isinstance(raw, dict):
        # An object where the protocol wants a JSON string (Ollama and some
        # llama.cpp builds do this). Same content, the right type.
        return raw, json.dumps(raw, ensure_ascii=False), True
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        return None, json.dumps(raw, ensure_ascii=False), False
    parsed = _loads_object(raw)
    if parsed is not None:
        return parsed, raw, False
    if not raw.strip():
        # No arguments at all is "no arguments": the empty object.
        return {}, "{}", True
    candidates: list[str] = []
    fenced = strip_code_fence(raw)
    if fenced is not None:
        candidates.append(fenced)
        candidates.append(strip_trailing_commas(fenced))
    candidates.append(strip_trailing_commas(raw))
    body = raw.strip()
    if body.startswith("{") and body.endswith("}") and body[1:].lstrip().startswith("{"):
        # {{"name": ...}}: never valid JSON. Qwen2.5-Coder's chat template
        # shows calls with doubled braces, and the model copies them.
        candidates.append(body[1:-1])
    try:
        decoded = _loads(raw)
    except ValueError:
        decoded = None
    if isinstance(decoded, str):
        # Double-encoded: a JSON string whose content is the JSON object.
        candidates.append(decoded)
        candidates.append(strip_trailing_commas(decoded))
    for candidate in candidates:
        parsed = _loads_object(candidate)
        if parsed is not None:
            return parsed, json.dumps(parsed, ensure_ascii=False), True
    return None, raw, False


def missing_required(schema, arguments: dict) -> list[str]:
    """Names the tool's schema requires that the arguments do not carry."""
    required = schema.get("required") if isinstance(schema, dict) else None
    if not isinstance(required, list):
        return []
    return [k for k in required if isinstance(k, str) and k not in arguments]


def parse_leaked_call(inner: str,
                      declared: Mapping[str, dict]) -> tuple[str, dict] | None:
    """The (name, arguments) inside one <tool_call> block, or None when it
    is not a COMPLETE call to a DECLARED tool. Nothing is ever added."""
    obj, _, _ = repair_arguments(inner)
    if not obj:
        return None
    name = obj.get("name")
    if not isinstance(name, str) or name not in declared:
        return None
    if "arguments" in obj:
        args = obj["arguments"]
    elif "parameters" in obj:
        args = obj["parameters"]
    else:
        args = {}
    if isinstance(args, str):
        args, _, _ = repair_arguments(args)
    if not isinstance(args, dict):
        return None
    if missing_required(declared[name], args):
        return None
    return name, args


# ---------------------------------------------------------------------------
# streaming text filters
# ---------------------------------------------------------------------------


def _partial_tag_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of
    `tag` - bytes that might be the start of the tag and must be held until
    the next chunk decides."""
    limit = min(len(text), len(tag) - 1)
    for size in range(limit, 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


class ThinkSplitter:
    """Splits "<think>reasoning</think>answer" into reasoning and text,
    incrementally.

    Only a reply that BEGINS with <think> (leading whitespace allowed) is
    split: that is the shape a thinking model produces when no reasoning
    parser is configured. A <think> later in the text, or a lone </think>,
    is the model writing about tags and is left alone. Whitespace directly
    around the two tags belongs to the tags and is dropped. An unterminated
    block (cut off by max_tokens) is all reasoning.
    """

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self):
        self._state = "start"        # start | think | text
        self._buf = ""
        self._pending_ws = ""        # trailing whitespace held inside think
        self._lead = False           # dropping whitespace after a tag
        self.split = False           # a think block was found

    def feed(self, text: str) -> list[tuple[str, str]]:
        """-> [("reasoning" | "text", piece), ...] in order."""
        out: list[tuple[str, str]] = []
        self._buf += text
        while True:
            if self._state == "start":
                stripped = self._buf.lstrip(_WS)
                if stripped.startswith(self.OPEN):
                    self._state = "think"
                    self.split = True
                    self._lead = True
                    self._buf = stripped[len(self.OPEN):]
                    continue
                if self.OPEN.startswith(stripped):
                    return out       # undecided: nothing but tag prefix yet
                self._state = "text"
                continue
            if self._state == "think":
                end = self._buf.find(self.CLOSE)
                if end >= 0:
                    self._reasoning(self._buf[:end], out, final=True)
                    self._buf = self._buf[end + len(self.CLOSE):]
                    self._state = "text"
                    self._lead = True
                    continue
                keep = _partial_tag_suffix(self._buf, self.CLOSE)
                cut = len(self._buf) - keep
                self._reasoning(self._buf[:cut], out, final=False)
                self._buf = self._buf[cut:]
                return out
            # text
            piece, self._buf = self._buf, ""
            if self._lead:
                piece = piece.lstrip(_WS)
                if not piece:
                    return out
                self._lead = False
            if piece:
                out.append(("text", piece))
            return out

    def _reasoning(self, piece: str, out: list, *, final: bool) -> None:
        if self._lead:
            piece = piece.lstrip(_WS)
            if not piece:
                if final:
                    self._pending_ws = ""
                return
            self._lead = False
        piece = self._pending_ws + piece
        body = piece.rstrip(_WS)
        self._pending_ws = "" if final else piece[len(body):]
        if body:
            out.append(("reasoning", body))

    def finish(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._state == "start":
            if self._buf:
                out.append(("text", self._buf))
        elif self._state == "think":
            self._reasoning(self._buf, out, final=True)
        self._buf = ""
        return out


def split_think(content: str) -> tuple[str | None, str | None]:
    """Whole-message form of ThinkSplitter: (reasoning, content)."""
    splitter = ThinkSplitter()
    pieces = splitter.feed(content) + splitter.finish()
    reasoning = "".join(p for kind, p in pieces if kind == "reasoning")
    text = "".join(p for kind, p in pieces if kind == "text")
    if not splitter.split:
        return None, content
    return (reasoning or None), (text or None)


def answer_only(content: str) -> str:
    """One whole answer without what the model thought first, for whoever acts
    on it (Phases 372 and 375). Also when only the closing tag is there: some
    models get the opening one in their prompt (DeepSeek R1, Qwen3.6). What the
    gateway hands on keeps such a tag, because it may be what the text is about."""
    thought, text = split_think(content)
    if thought is None and text == content:
        before, tag, after = content.partition(ThinkSplitter.CLOSE)
        return after.lstrip() if tag else before
    return text or ""


class LeakedToolCallFilter:
    """Finds <tool_call>...</tool_call> blocks in streamed text.

    A model whose server-side tool parser did not match leaves its call in
    the text, and that call can be recovered. But the same characters also
    appear when a model is only TALKING about tool calls: an example in a
    code block, the format quoted in backticks, a file or log it is echoing.
    Turning one of those into a call would run a tool nobody asked for, so
    a block becomes a call only when all of these hold:

        - parse_leaked_call accepts it (complete, declared, required fields)
        - it starts its own line (nothing but whitespace before it there),
          which rules out an inline `quoted` mention
        - it is not inside a ``` or ~~~ fenced code block
        - nothing but whitespace or further calls follows it, to the end
          of the reply: a model that calls a tool stops talking

    The last rule means a recovered call is only known at the END of the
    reply, so calls are held and emitted from finish(). If text does follow,
    everything held is released as the exact text it was.

    Text outside a block passes through as it arrives. Trailing whitespace
    is held until the next character shows what follows it, so the
    whitespace between the prose and a recovered call can be dropped.
    """

    OPEN = "<tool_call>"
    CLOSE = "</tool_call>"

    def __init__(self, declared: Mapping[str, dict]):
        self._declared = declared
        self._buf = ""
        self._holding = False        # inside an open <tool_call>
        self._pending_ws = ""
        self._line = ""              # the current line of passed-through text
        self._in_fence = False       # inside a fenced code block
        self._call_ok = False        # the open block may become a call
        self._calls: list[tuple[str, dict]] = []
        self._held_raw = ""          # the exact text the held calls were

    # -- where are we in the text ---------------------------------------------

    def _track(self, text: str) -> None:
        """Follow line starts and code fences through passed-through text."""
        parts = text.split("\n")
        for i, part in enumerate(parts):
            self._line += part
            if i < len(parts) - 1:               # this line just ended
                if self._line.lstrip().startswith(("```", "~~~")):
                    self._in_fence = not self._in_fence
                self._line = ""
        if len(self._line) > 256:                # only its start matters
            self._line = self._line[:256]

    def _may_be_a_call(self) -> bool:
        return not self._in_fence and not self._line.strip()

    # -- input ----------------------------------------------------------------

    def feed(self, text: str) -> list[tuple[str, object]]:
        """-> [("text", str), ...]. Calls come from finish()."""
        out: list[tuple[str, object]] = []
        self._buf += text
        while True:
            if not self._holding:
                start = self._buf.find(self.OPEN)
                if start >= 0:
                    self._text(self._buf[:start], out)
                    self._buf = self._buf[start + len(self.OPEN):]
                    self._holding = True
                    self._call_ok = self._may_be_a_call()
                    continue
                keep = _partial_tag_suffix(self._buf, self.OPEN)
                cut = len(self._buf) - keep
                self._text(self._buf[:cut], out)
                self._buf = self._buf[cut:]
                return out
            end = self._buf.find(self.CLOSE)
            if end < 0:
                return out           # still inside the block
            inner = self._buf[:end]
            self._buf = self._buf[end + len(self.CLOSE):]
            self._holding = False
            raw = self.OPEN + inner + self.CLOSE
            parsed = (parse_leaked_call(inner, self._declared)
                      if self._call_ok else None)
            if parsed is None:
                self._text(raw, out)
            else:
                # Held: it is a call only if the reply ends here.
                self._held_raw += self._pending_ws + raw
                self._pending_ws = ""
                self._calls.append(parsed)

    def _text(self, piece: str, out: list) -> None:
        if not piece:
            return
        if self._calls:
            if not piece.strip(_WS):
                self._held_raw += piece      # whitespace between calls
                return
            # Text after a "call": it was not one. Give it all back.
            piece = self._held_raw + piece
            self._calls = []
            self._held_raw = ""
        self._track(piece)
        piece = self._pending_ws + piece
        body = piece.rstrip(_WS)
        self._pending_ws = piece[len(body):]
        if body:
            out.append(("text", body))

    def finish(self) -> list[tuple[str, object]]:
        """-> the last text, then ("call", (name, arguments)) for each
        recovered call."""
        out: list[tuple[str, object]] = []
        if self._holding:
            # Never closed: it was text all along.
            self._holding = False
            self._text(self.OPEN + self._buf, out)
        else:
            self._text(self._buf, out)
        self._buf = ""
        if self._calls:
            # The whitespace between the prose and the calls goes with them.
            out.extend(("call", parsed) for parsed in self._calls)
            self._calls = []
            self._held_raw = ""
        elif self._pending_ws:
            out.append(("text", self._pending_ws))
        self._pending_ws = ""
        return out


# ---------------------------------------------------------------------------
# upstream OpenAI chat -> canonical events
# ---------------------------------------------------------------------------


def sse_data(event_text: str) -> str | None:
    """The data payload of one SSE event (its `data:` lines joined by
    newlines), or None for an event with no data (a comment, a bare
    `event:` line)."""
    lines = []
    # Split on "\n" only. str.splitlines() also breaks at U+2028, U+2029 and
    # U+0085, which are legal INSIDE a JSON string and which model servers
    # write raw: a chunk carrying one would be cut in half and lost.
    for line in event_text.split("\n"):
        line = line.rstrip("\r")
        if line.startswith("data:"):
            value = line[5:]
            lines.append(value[1:] if value.startswith(" ") else value)
    return "\n".join(lines) if lines else None


def sse_event(data, *, event: str | None = None) -> str:
    """One well-formed SSE event: optional `event:` line, one `data:` line
    of compact JSON (or the given string), a blank line."""
    body = data if isinstance(data, str) else json.dumps(
        data, ensure_ascii=False, separators=(",", ":"))
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {body}\n\n"


def _error_message(chunk: dict) -> str:
    err = chunk.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err)
    if isinstance(err, str) and err:
        return err
    return str(chunk.get("message") or "the model server reported an error")


def synth_call_id(seed: str, index: int, name: str) -> str:
    # surrogatepass: a model server's name can hold a lone surrogate (an
    # unpaired JSON escape); hashing it must not fail the turn (round 4).
    digest = hashlib.sha256(
        f"{seed}:{index}:{name}".encode("utf-8", "surrogatepass")).hexdigest()
    return f"call_{digest[:24]}"


class ChatStreamNormalizer:
    """OpenAI chat-completion chunks in, canonical events out.

    Text and reasoning flow through as they arrive. Tool calls are held
    until the turn ends and emitted WHOLE, in order: only a complete call
    can be validated and repaired, and a client must never be handed half
    of an argument string that later turns out not to be JSON.

    Only choice 0 is read. A request for several choices (n > 1) is not
    something this middleware understands; the gateway relays it untouched.
    """

    def __init__(self, options: MiddlewareOptions | None = None):
        self.options = options or MiddlewareOptions()
        self._think = ThinkSplitter() if self.options.split_think else None
        leak_on = (self.options.repair_tools and self.options.tools_allowed
                   and bool(self.options.declared_tools))
        self._leak = (LeakedToolCallFilter(self.options.declared_tools)
                      if leak_on else None)
        self._slots: dict[int, dict] = {}
        self._remap: dict[int, int] = {}
        self._next_index = 0
        self.dropped_calls = 0       # cut off before they were complete
        self._started = False
        self._upstream_reasoning = False
        self._finish_reason: str | None = None
        self._stop_sequence: str | None = None
        self._usage = Usage()
        self._raw_usage: dict | None = None
        self._failed = False
        self.done = False            # saw the [DONE] sentinel
        self.first_token = False     # a chunk carried model output
        self.repairs = 0
        self.tool_calls = 0

    # -- input -------------------------------------------------------------

    def feed_sse(self, event_text: str) -> list:
        """One SSE event as the model client yields it."""
        data = sse_data(event_text)
        if data is None:
            return []
        if data.strip() == "[DONE]":
            self.done = True
            return []
        from app.safe_json import safe_json_loads

        try:
            chunk = safe_json_loads(data)
        except (ValueError, RecursionError):
            # RecursionError: nested too deeply to parse; skipped like any
            # other chunk that is not JSON (review round 3, conf9).
            return []
        return self.feed_chunk(chunk)

    def feed_chunk(self, chunk) -> list:
        if not isinstance(chunk, dict) or self._failed:
            return []
        if chunk.get("error") or chunk.get("object") == "error":
            self._failed = True
            return [StreamError(_error_message(chunk))]
        events: list = []
        if not self._started:
            self._started = True
            created = chunk.get("created")
            events.append(StreamStart(
                chunk.get("id") if isinstance(chunk.get("id"), str) else None,
                chunk.get("model") if isinstance(chunk.get("model"), str)
                else None,
                created if isinstance(created, int)
                and not isinstance(created, bool) else None))
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self._usage = Usage.from_openai(usage)
            self._raw_usage = usage
        choices = chunk.get("choices")
        choice = None
        if isinstance(choices, list):
            for candidate in choices:
                if isinstance(candidate, dict) and candidate.get("index", 0) == 0:
                    choice = candidate
                    break
        if choice is None:
            return events
        delta = choice.get("delta")
        if isinstance(delta, dict):
            reasoning = delta.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                self.first_token = True
                if not self._upstream_reasoning:
                    # The server splits reasoning itself: ours stands down,
                    # releasing anything it was still deciding about.
                    self._upstream_reasoning = True
                    events.extend(self._flush_think())
                events.append(ReasoningDelta(reasoning))
            content = delta.get("content")
            if isinstance(content, str) and content:
                self.first_token = True
                events.extend(self._content(content))
            calls = delta.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict):
                        self.first_token = True
                        self._accumulate(call)
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason:
            self._finish_reason = finish_reason
            # vLLM names the matched stop string in `stop_reason`, SGLang
            # in `matched_stop`. A token id (an int) is not a stop string.
            for key in ("stop_reason", "matched_stop"):
                stop = choice.get(key)
                if isinstance(stop, str) and stop:
                    self._stop_sequence = stop
                    break
        return events

    # -- text pipeline -----------------------------------------------------

    def _flush_think(self) -> list:
        if self._think is None:
            return []
        pieces = self._think.finish()
        self._think = None
        return self._route(pieces)

    def _content(self, text: str) -> list:
        if self._think is not None and not self._upstream_reasoning:
            return self._route(self._think.feed(text))
        return self._route([("text", text)])

    def _route(self, pieces: list[tuple[str, str]]) -> list:
        events: list = []
        for kind, piece in pieces:
            if kind == "reasoning":
                events.append(ReasoningDelta(piece))
            elif self._leak is None:
                events.append(TextDelta(piece))
            else:
                events.extend(self._leaked(self._leak.feed(piece)))
        return events

    def _leaked(self, pieces: list[tuple[str, object]]) -> list:
        events: list = []
        for kind, value in pieces:
            if kind == "text":
                events.append(TextDelta(value))
                continue
            name, arguments = value
            index = self._next_index
            self._next_index += 1
            self.tool_calls += 1
            self.repairs += 1
            events.append(ToolCallEvent(ToolCall(
                index=index,
                id=synth_call_id(self.options.id_seed, index, name),
                name=name,
                arguments=json.dumps(arguments, ensure_ascii=False),
                parsed=arguments, repaired=True, leaked=True)))
        return events

    # -- structured tool calls ---------------------------------------------

    def _accumulate(self, call: dict) -> None:
        fn = call.get("function")
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get("name")
        index = call.get("index")
        if not isinstance(index, int) or isinstance(index, bool):
            # No index (some servers send each call whole, unnumbered): a
            # fragment that names a function starts a new call, anything
            # else continues the last one.
            if (isinstance(name, str) and name) or not self._slots:
                index = (max(self._slots) + 1) if self._slots else 0
            else:
                index = max(self._slots)
        call_id = call.get("id") if isinstance(call.get("id"), str) else ""
        index = self._remap.get(index, index)
        slot = self._slots.get(index)
        if (slot is not None and call_id and slot["id"]
                and call_id != slot["id"] and isinstance(name, str) and name):
            # A second call under an index that is already taken (some
            # servers number every parallel call 0). A new id with a new
            # name is a new call; gluing it on would invent a tool name.
            fresh = max(self._slots) + 1
            self._remap[index] = fresh
            index, slot = fresh, None
        if slot is None:
            slot = self._slots[index] = {"id": None, "name": "",
                                         "arguments": "", "object": None,
                                         "extra": None}
        if call_id:
            slot["id"] = call_id
        if isinstance(name, str) and name and name != slot["name"]:
            # Names arrive whole in the first fragment; a server that
            # repeats the name on every fragment must not double it.
            slot["name"] += name
        arguments = fn.get("arguments")
        if isinstance(arguments, str):
            slot["arguments"] += arguments
        elif isinstance(arguments, dict):
            slot["object"] = arguments
        if isinstance(call.get("extra_content"), dict):
            slot["extra"] = call["extra_content"]

    def _drop_truncated_call(self) -> None:
        """The reply hit its token limit. If that fell inside the LAST tool
        call (its arguments are not a complete JSON object as written), the
        call was never finished and is not handed to anyone: a client
        dispatches whatever call it is given. Earlier calls are whole."""
        if not self._slots:
            return
        last = max(self._slots)
        slot = self._slots[last]
        if slot["object"] is None and _loads_object(slot["arguments"]) is None:
            del self._slots[last]
            self.dropped_calls += 1

    def _structured(self) -> list:
        events: list = []
        for key in sorted(self._slots):
            slot = self._slots[key]
            raw = slot["object"] if slot["object"] is not None \
                else slot["arguments"]
            if not slot["name"] and not raw:
                continue             # an empty fragment, not a call
            if self.options.repair_tools and isinstance(raw, str) \
                    and not raw.strip() and missing_required(
                        self.options.declared_tools.get(slot["name"]), {}):
                # No arguments for a tool that requires some. Reading that
                # as {} would hand over a call the model never completed.
                parsed, text, repaired = None, raw, False
            elif self.options.repair_tools:
                parsed, text, repaired = repair_arguments(raw)
            elif isinstance(raw, str):
                parsed, text, repaired = _loads_object(raw), raw, False
            else:
                parsed, text, repaired = raw, json.dumps(
                    raw, ensure_ascii=False), False
            index = self._next_index
            self._next_index += 1
            self.tool_calls += 1
            if repaired:
                self.repairs += 1
            events.append(ToolCallEvent(ToolCall(
                index=index,
                id=slot["id"] or synth_call_id(
                    self.options.id_seed, index, slot["name"]),
                name=slot["name"], arguments=text, parsed=parsed,
                repaired=repaired, extra_content=slot["extra"])))
        self._slots = {}
        return events

    # -- end ---------------------------------------------------------------

    def finish(self) -> list:
        """Flush at the end of the upstream stream. Ends with exactly one
        Finish, or one StreamError when the stream stopped without either a
        finish_reason or [DONE] (a cut connection is not a finished turn).
        Nothing after a StreamError that was already emitted."""
        if self._failed:
            return []
        cut = self._finish_reason is None and not self.done
        events = self._flush_think()
        if self._leak is not None:
            pieces = self._leak.finish()
            if cut or self._finish_reason == "length":
                # An unfinished reply did not "end" with these calls.
                pieces = [p for p in pieces if p[0] == "text"]
            events.extend(self._leaked(pieces))
            self._leak = None
        if cut:
            # The connection was cut. Tool calls still being assembled are
            # not handed out: the model had not finished them.
            self.dropped_calls += len(self._slots)
            self._slots = {}
            self._failed = True
            events.append(StreamError(
                "the model server closed the stream before the reply "
                "finished"))
            return events
        if self._finish_reason == "length":
            self._drop_truncated_call()
        events.extend(self._structured())
        finish_reason = self._finish_reason
        if self.tool_calls and finish_reason in (None, "stop"):
            # The reply carries calls the client must run. A server whose
            # parser missed them said "stop"; the truth is tool_calls.
            finish_reason = "tool_calls"
        events.append(Finish(
            finish_reason=finish_reason,
            stop_sequence=(self._stop_sequence
                           if finish_reason == "stop" else None),
            usage=self._usage, raw_usage=self._raw_usage))
        return events


class UpstreamShapeError(ValueError):
    """The model server answered 200 with a body that is not a chat
    completion (no choices). Not something to paper over."""


def normalize_completion(response: dict,
                         options: MiddlewareOptions | None = None
                         ) -> CanonicalMessage:
    """A whole (non-streamed) chat completion -> CanonicalMessage, through
    the same state machines the stream uses."""
    if not isinstance(response, dict):
        raise UpstreamShapeError("the model server's reply is not an object")
    if response.get("error") or response.get("object") == "error":
        raise UpstreamShapeError(_error_message(response))
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], dict):
        raise UpstreamShapeError(
            "the model server's reply has no choices")
    choice = choices[0]
    message = choice.get("message")
    message = message if isinstance(message, dict) else {}
    delta: dict = {}
    for key in ("reasoning_content", "reasoning", "content"):
        if isinstance(message.get(key), str):
            delta[key] = message[key]
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        delta["tool_calls"] = [
            {**call, "index": i} for i, call in enumerate(calls)
            if isinstance(call, dict)]
    chunk = {
        "id": response.get("id"), "model": response.get("model"),
        "created": response.get("created"), "usage": response.get("usage"),
        "choices": [{
            "index": 0, "delta": delta,
            "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"),
            "matched_stop": choice.get("matched_stop"),
        }],
    }
    normalizer = ChatStreamNormalizer(options)
    normalizer.done = True           # a complete body is a finished turn
    events = normalizer.feed_chunk(chunk) + normalizer.finish()
    return collect_message(events, repairs=normalizer.repairs)


def collect_message(events: list, *, repairs: int = 0) -> CanonicalMessage:
    """Fold canonical events into one message (tests and the non-streaming
    path). Raises UpstreamShapeError on a StreamError."""
    reasoning: list[str] = []
    text: list[str] = []
    calls: list[ToolCall] = []
    start = StreamStart(None, None, None)
    finish = Finish(None, None, Usage())
    for event in events:
        if isinstance(event, StreamStart):
            start = event
        elif isinstance(event, ReasoningDelta):
            reasoning.append(event.text)
        elif isinstance(event, TextDelta):
            text.append(event.text)
        elif isinstance(event, ToolCallEvent):
            calls.append(event.call)
        elif isinstance(event, Finish):
            finish = event
        elif isinstance(event, StreamError):
            raise UpstreamShapeError(event.message)
    return CanonicalMessage(
        reasoning="".join(reasoning) or None,
        content="".join(text) or None,
        tool_calls=calls,
        finish_reason=finish.finish_reason,
        stop_sequence=finish.stop_sequence,
        usage=finish.usage, raw_usage=finish.raw_usage,
        upstream_id=start.upstream_id, model=start.model,
        created=start.created, repairs=repairs)


# ---------------------------------------------------------------------------
# canonical -> OpenAI chat (the /v1/chat/completions path)
# ---------------------------------------------------------------------------


def _openai_tool_call(call: ToolCall, *, with_index: bool) -> dict:
    out = {"id": call.id, "type": "function",
           "function": {"name": call.name, "arguments": call.arguments}}
    if call.extra_content:
        out["extra_content"] = call.extra_content
    return {"index": call.index, **out} if with_index else out


def apply_to_completion(response: dict, message: CanonicalMessage) -> dict:
    """The upstream completion with choice 0's message rewritten from the
    canonical one. Every other field (id, created, usage, extra choices,
    vendor fields) is the server's, untouched."""
    out = dict(response)
    choices = list(response["choices"])
    choice = dict(choices[0])
    upstream = choice.get("message")
    new = dict(upstream) if isinstance(upstream, dict) else {}
    new.setdefault("role", "assistant")
    if message.content is None and not message.tool_calls \
            and new.get("content") == "":
        pass                    # an empty reply stays the empty string
    else:
        new["content"] = message.content
    if message.reasoning is not None:
        key = ("reasoning" if "reasoning" in new
               and "reasoning_content" not in new else "reasoning_content")
        new[key] = message.reasoning
    if message.tool_calls:
        new["tool_calls"] = [_openai_tool_call(c, with_index=False)
                             for c in message.tool_calls]
    elif new.get("tool_calls"):
        new.pop("tool_calls")
    choice["message"] = new
    choice["finish_reason"] = message.finish_reason
    choices[0] = choice
    out["choices"] = choices
    return out


def chat_message_from_canonical(message: CanonicalMessage) -> dict:
    """The assistant turn as an OpenAI chat message - the form a later
    request replays it in (the Responses store keeps conversations this
    way). Tool-call arguments are the text the client was given."""
    out: dict = {"role": "assistant", "content": message.content}
    if message.reasoning:
        out["reasoning_content"] = message.reasoning
    if message.tool_calls:
        out["tool_calls"] = [_openai_tool_call(c, with_index=False)
                             for c in message.tool_calls]
    elif out["content"] is None:
        out["content"] = ""
    return out


class OpenAIStreamEncoder:
    """Canonical events -> OpenAI chat-completion chunks.

    Mirrors the upstream as closely as the canonical form allows: the
    server's own id / model / created on every chunk, a finish chunk only
    when there is a finish reason to report, a usage chunk only when the
    client asked for one (stream_options.include_usage) AND the server
    reported usage.
    """

    def __init__(self, *, fallback_id: str, fallback_model: str,
                 include_usage: bool = False):
        self._id = fallback_id
        self._model = fallback_model
        self._created: int | None = None
        self._include_usage = include_usage
        self._role_sent = False

    def _chunk(self, delta: dict, finish_reason: str | None = None) -> str:
        if not self._role_sent:
            delta = {"role": "assistant", **delta}
            self._role_sent = True
        body: dict = {"id": self._id, "object": "chat.completion.chunk"}
        if self._created is not None:
            body["created"] = self._created
        body["model"] = self._model
        body["choices"] = [{"index": 0, "delta": delta,
                            "finish_reason": finish_reason}]
        return sse_event(body)

    def feed(self, event) -> list[str]:
        if isinstance(event, StreamStart):
            self._id = event.upstream_id or self._id
            self._model = event.model or self._model
            self._created = event.created
            return []
        if isinstance(event, ReasoningDelta):
            return [self._chunk({"reasoning_content": event.text})]
        if isinstance(event, TextDelta):
            return [self._chunk({"content": event.text})]
        if isinstance(event, ToolCallEvent):
            return [self._chunk({"tool_calls": [
                _openai_tool_call(event.call, with_index=True)]})]
        if isinstance(event, Finish):
            out = []
            if event.finish_reason is not None:
                out.append(self._chunk({}, event.finish_reason))
            if self._include_usage and event.raw_usage is not None:
                body: dict = {"id": self._id,
                              "object": "chat.completion.chunk"}
                if self._created is not None:
                    body["created"] = self._created
                body["model"] = self._model
                body["choices"] = []
                body["usage"] = event.raw_usage
                out.append(sse_event(body))
            out.append(sse_event("[DONE]"))
            return out
        if isinstance(event, StreamError):
            return [sse_event({"error": {"message": event.message,
                                         "type": "api_error"}})]
        return []


# ---------------------------------------------------------------------------
# token estimate (when the server has no /tokenize)
# ---------------------------------------------------------------------------

# Bytes of UTF-8 per token. English prose averages about 4, code about 3;
# 3.5 leans toward over-counting, which is the safe side for "will this
# fit". It is an ESTIMATE and every caller labels it one.
ESTIMATE_BYTES_PER_TOKEN = 3.5
ESTIMATE_TOKENS_PER_MESSAGE = 4      # role markers and separators


def _system_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n\n".join(part["text"] for part in content or []
                       if isinstance(part, dict) and isinstance(part.get("text"), str))


def _with_note(message: dict, notes: list[str], *, before: bool) -> dict:
    """A user message with `notes` before or after what it says."""
    content = message.get("content")
    if isinstance(content, list):
        parts = [{"type": "text", "text": note} for note in notes]
        return {**message, "content": parts + content if before else content + parts}
    said = [*notes, content] if before else [content, *notes]
    return {**message, "content": "\n\n".join(text for text in said if text)}


def one_system_first(messages):
    """The conversation with one system message at most, and that one first.

    Coding agents say things as the system while a conversation goes on. Many
    chat templates do not take that: Qwen3.5 to 3.8 refuse the request, gpt-oss
    and MiniMax leave the message out without a word (Phase 387). So a later
    one becomes part of the user's turn, at the place where it stood: moved to
    the front it would change the prefix that the server has cached.
    """
    if not isinstance(messages, list) or not all(
            isinstance(m, dict) and isinstance(m.get("content"), (str, list, type(None)))
            for m in messages):
        return messages                         # the model server says what is wrong
    is_system = [m.get("role") in ("system", "developer") for m in messages]
    lead = is_system.index(False) if False in is_system else len(messages)
    out = messages[:lead]
    if lead > 1:
        out = [{"role": "system", "content": "\n\n".join(
            text for text in map(_system_text, out) if text)}]
    elif lead:
        out = [{**out[0], "role": "system"}]
    notes: list[str] = []
    for message, system in zip(messages[lead:], is_system[lead:]):
        role = message.get("role")
        if system:
            text = _system_text(message)
            if text:
                notes.append(f"<system_message>\n{text}\n</system_message>")
                if out and out[-1].get("role") == "user":
                    out[-1] = _with_note(out[-1], notes, before=False)
                    notes = []
            continue
        # The answers to a tool call stay right behind it.
        if notes and role == "user":
            message, notes = _with_note(message, notes, before=True), []
        elif notes and role != "tool":
            out.append(_with_note({"role": "user"}, notes, before=True))
            notes = []
        out.append(message)
    if notes:
        out.append(_with_note({"role": "user"}, notes, before=True))
    return out


NO_ANSWER = "(no answer)"


def name_empty_replies(messages):
    """The conversation with words in every earlier reply of the model.

    A model sometimes ends a reply without an answer and without a call. The
    chat templates of Ministral 3 and Mistral Large 4 refuse every request with
    such a reply in it, so the conversation could never go on (Phase 387). Left
    out, two user messages would follow each other, which others refuse. The
    last message stays as it is: a client may ask to have it continued.
    """
    if not isinstance(messages, list):
        return messages
    return [{**m, "content": NO_ANSWER}
            if isinstance(m, dict) and m.get("role") == "assistant"
            and not m.get("content") and not m.get("tool_calls") else m
            for m in messages[:-1]] + messages[-1:]


def _message_text(message: dict) -> str:
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
    for key in ("reasoning_content", "name", "tool_call_id"):
        if isinstance(message.get(key), str):
            parts.append(message[key])
    for call in message.get("tool_calls") or []:
        if isinstance(call, dict):
            parts.append(json.dumps(call.get("function") or {},
                                    ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def estimate_tokens(payload: dict) -> int:
    """A deterministic estimate of an OpenAI-shaped request's input
    tokens: UTF-8 bytes of every message's text and of the tool
    definitions, divided by ESTIMATE_BYTES_PER_TOKEN, plus a few tokens of
    framing per message. Images are not counted (their cost is the model's
    business and unknown here). Same input, same number, always.

    It only MEASURES, so it never raises: a lone UTF-16 surrogate (a
    file name that is not UTF-8, an unpaired escape from a server) counts
    as the 3 bytes "surrogatepass" gives it. A strict encode here used to
    stop every request of a session before it was sent (Phase 119 review
    round 4, conf9)."""
    messages = [m for m in payload.get("messages") or []
                if isinstance(m, dict)]
    size = sum(len(_message_text(m).encode("utf-8", "surrogatepass"))
               for m in messages)
    tools = payload.get("tools")
    if tools:
        size += len(json.dumps(tools, ensure_ascii=False,
                               sort_keys=True).encode("utf-8", "surrogatepass"))
    return (math.ceil(size / ESTIMATE_BYTES_PER_TOKEN)
            + ESTIMATE_TOKENS_PER_MESSAGE * len(messages))
