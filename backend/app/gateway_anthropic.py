"""Anthropic Messages API <-> OpenAI chat completions (Phase 116).

POST /v1/messages lets a client that speaks Anthropic's protocol (Claude
Code, the Anthropic SDKs) drive a model served by vLLM / SGLang / llama.cpp
/ Ollama. Two pure translations live here:

    request    to_openai(body)            Anthropic request -> chat payload
    response   message_from_canonical()   whole reply -> Anthropic message
               AnthropicStreamEncoder     canonical events -> Anthropic SSE

The response side reads the canonical events gateway_middleware produces,
so thinking split out of <think> tags and repaired tool calls arrive here
already clean.

Fidelity rules (the long form is in DECISIONS.md):

    - The translation is deterministic: the same Anthropic request always
      becomes the same chat payload, byte for byte, so the model server's
      prefix cache keeps hitting across the turns of an agent session.
      cache_control markers are dropped (local engines cache prefixes
      automatically; there is nothing to mark).
    - Nothing a local model cannot honour is silently pretended: a PDF, an
      unknown block type or a forced call to an unavailable tool is a 400
      that says so. Server-side tools (web search, code execution) cannot
      run here; they are left out and NAMED in `dropped_tools`.
    - A tool call whose arguments are not a JSON object cannot be
      expressed as `tool_use.input`. It is an error, never an empty input.
    - Token counts are the model server's or null. input_tokens excludes
      cache reads, as Anthropic defines it, so the three input fields
      still sum to the prompt size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .gateway_middleware import (
    CanonicalMessage,
    Finish,
    ReasoningDelta,
    StreamError,
    StreamStart,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    Usage,
    sse_event,
)

# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    402: "billing_error",
    409: "conflict_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "overloaded_error",
    504: "timeout_error",
    529: "overloaded_error",
}


def error_type_for_status(status: int) -> str:
    """Anthropic's error `type` for an HTTP status. 503 (a model that is
    still loading, no server to route to) reads as overloaded_error: the
    one type that tells a client "the same request may work shortly"."""
    if status in _ERROR_TYPES:
        return _ERROR_TYPES[status]
    return "invalid_request_error" if 400 <= status < 500 else "api_error"


def error_body(status: int, message: str,
               error_type: str | None = None, *,
               request_id: str | None = None) -> dict:
    """Anthropic's error envelope. request_id (also sent as the
    `request-id` header) is what the SDKs attach to the exception."""
    body: dict = {"type": "error",
                  "error": {"type": error_type or error_type_for_status(status),
                            "message": message}}
    if request_id:
        body["request_id"] = request_id
    return body


class AnthropicRequestError(ValueError):
    """The request cannot be served as asked. status + message go back to
    the client in Anthropic's error envelope."""

    def __init__(self, message: str, *, status: int = 400):
        super().__init__(message)
        self.status = status
        self.message = message


class UnparseableToolCall(ValueError):
    """The model called a tool with arguments that are not a JSON object,
    even after syntactic repair. Anthropic's tool_use.input must be an
    object, and an invented one could run a tool with the wrong input."""

    def __init__(self, call: ToolCall):
        self.call = call
        super().__init__(
            f"the model called the tool '{call.name}' with arguments that "
            f"are not valid JSON, so the call cannot be passed on: "
            f"{call.arguments[:200]!r}")


# ---------------------------------------------------------------------------
# request: Anthropic -> OpenAI chat
# ---------------------------------------------------------------------------


@dataclass
class AnthropicTranslation:
    payload: dict                       # chat payload, no "stream" key
    stream: bool
    stop_sequences: list[str]
    dropped_tools: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    session_hint: str | None = None     # metadata.user_id, for replica affinity


def _fail(message: str, status: int = 400):
    raise AnthropicRequestError(message, status=status)


def _text_blocks(value, where: str) -> str:
    """`system` or a tool_result body: a string, or text blocks."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        _fail(f"{where}: expected a string or a list of content blocks")
    parts = []
    for block in value:
        if not isinstance(block, dict) or block.get("type") != "text" \
                or not isinstance(block.get("text"), str):
            _fail(f"{where}: only text blocks are supported here")
        parts.append(block["text"])
    return "\n\n".join(parts)


def _image_part(block: dict, where: str) -> dict:
    source = block.get("source")
    if not isinstance(source, dict):
        _fail(f"{where}: image block has no source")
    kind = source.get("type")
    if kind == "base64":
        media = source.get("media_type")
        data = source.get("data")
        if not isinstance(media, str) or not isinstance(data, str):
            _fail(f"{where}: base64 image needs media_type and data")
        url = f"data:{media};base64,{data}"
    elif kind == "url":
        url = source.get("url")
        if not isinstance(url, str) or not url:
            _fail(f"{where}: url image needs a url")
    else:
        _fail(f"{where}: image source type {kind!r} is not supported "
              f"(use base64 or url)")
    return {"type": "image_url", "image_url": {"url": url}}


def _document_text(block: dict, where: str) -> str:
    source = block.get("source")
    if isinstance(source, dict) and source.get("type") == "text" \
            and isinstance(source.get("data"), str):
        return source["data"]
    _fail(f"{where}: document blocks other than plain text are not "
          f"supported by locally served models (a PDF cannot be read here; "
          f"send its text instead)")


def _join_parts(parts: list[dict]):
    """OpenAI `content` for a list of text/image parts: one string when it
    is all text (what every chat template handles), else the parts array."""
    if all(p["type"] == "text" for p in parts):
        return "\n\n".join(p["text"] for p in parts)
    return parts


def _tool_result(block: dict, where: str) -> tuple[dict, list[dict]]:
    """One tool_result block -> (the tool message, images it carried).
    An OpenAI tool message is text; images go to the user message that
    follows, which is the only place a chat template can render them."""
    tool_use_id = block.get("tool_use_id")
    if not isinstance(tool_use_id, str) or not tool_use_id:
        _fail(f"{where}: tool_result needs a tool_use_id")
    body = block.get("content")
    texts: list[str] = []
    images: list[dict] = []
    if isinstance(body, str):
        texts.append(body)
    elif isinstance(body, list):
        for item in body:
            if not isinstance(item, dict):
                _fail(f"{where}: tool_result content blocks must be objects")
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif item.get("type") == "image":
                images.append(_image_part(item, where))
            elif item.get("type") == "tool_reference":
                # Claude Code's tool search: the result names a tool that
                # is now available. A local model can read that as text.
                name = item.get("tool_name") or item.get("name")
                if isinstance(name, str) and name:
                    texts.append(f"Tool available: {name}")
            else:
                _fail(f"{where}: tool_result content block type "
                      f"{item.get('type')!r} is not supported")
    elif body is not None:
        _fail(f"{where}: tool_result content must be a string or blocks")
    text = "\n".join(texts)
    if block.get("is_error") is True:
        # A chat tool message has no error flag, so the failure has to be
        # in the words or the model cannot tell the call failed.
        if not text.strip():
            text = "Error: the tool call failed and returned no output."
        elif not text.lstrip().lower().startswith("error"):
            text = f"Error: {text}"
    message = {"role": "tool", "tool_call_id": tool_use_id, "content": text}
    return message, images


def _user_message(content, where: str) -> list[dict]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        _fail(f"{where}: content must be a string or a list of blocks")
    out: list[dict] = []
    parts: list[dict] = []
    for i, block in enumerate(content):
        here = f"{where}.content[{i}]"
        if not isinstance(block, dict):
            _fail(f"{here}: content blocks must be objects")
        kind = block.get("type")
        if kind == "text":
            if not isinstance(block.get("text"), str):
                _fail(f"{here}: text block needs a text string")
            parts.append({"type": "text", "text": block["text"]})
        elif kind == "image":
            parts.append(_image_part(block, here))
        elif kind == "document":
            parts.append({"type": "text",
                          "text": _document_text(block, here)})
        elif kind == "tool_result":
            message, images = _tool_result(block, here)
            out.append(message)
            if images:
                parts.append({
                    "type": "text",
                    "text": f"Image returned by tool call "
                            f"{message['tool_call_id']}:"})
                parts.extend(images)
        else:
            _fail(f"{here}: content block type {kind!r} is not supported "
                  f"in a user message")
    if parts:
        out.append({"role": "user", "content": _join_parts(parts)})
    return out


def _assistant_message(content, where: str) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if not isinstance(content, list):
        _fail(f"{where}: content must be a string or a list of blocks")
    texts: list[str] = []
    thinking: list[str] = []
    calls: list[dict] = []
    for i, block in enumerate(content):
        here = f"{where}.content[{i}]"
        if not isinstance(block, dict):
            _fail(f"{here}: content blocks must be objects")
        kind = block.get("type")
        if kind == "text":
            if not isinstance(block.get("text"), str):
                _fail(f"{here}: text block needs a text string")
            texts.append(block["text"])
        elif kind == "thinking":
            if isinstance(block.get("thinking"), str) and block["thinking"]:
                thinking.append(block["thinking"])
        elif kind == "redacted_thinking":
            continue        # opaque to anything but Anthropic's own models
        elif kind == "tool_use":
            name, call_id = block.get("name"), block.get("id")
            if not isinstance(name, str) or not name \
                    or not isinstance(call_id, str) or not call_id:
                _fail(f"{here}: tool_use needs an id and a name")
            arguments = block.get("input")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                _fail(f"{here}: tool_use input must be an object")
            calls.append({"id": call_id, "type": "function", "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False)}})
        else:
            _fail(f"{here}: content block type {kind!r} is not supported "
                  f"in an assistant message")
    message: dict = {"role": "assistant",
                     "content": "\n\n".join(texts) if texts else None}
    if thinking:
        message["reasoning_content"] = "\n\n".join(thinking)
    if calls:
        message["tool_calls"] = calls
    elif message["content"] is None:
        message["content"] = ""
    return message


def _tools(raw, dropped: list[str]) -> list[dict]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        _fail("tools: expected a list")
    out = []
    for i, tool in enumerate(raw):
        if not isinstance(tool, dict):
            _fail(f"tools[{i}]: expected an object")
        kind = tool.get("type")
        if kind not in (None, "custom") or "input_schema" not in tool:
            # A server-side or Anthropic-defined tool (web_search_*,
            # bash_*, text_editor_*, computer_*): its behaviour lives in
            # Anthropic's API, not in a schema a local model can read.
            dropped.append(str(kind or tool.get("name") or f"tools[{i}]"))
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            _fail(f"tools[{i}]: a tool needs a name")
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            _fail(f"tools[{i}]: input_schema must be an object")
        function: dict = {"name": name}
        if isinstance(tool.get("description"), str):
            function["description"] = tool["description"]
        function["parameters"] = schema
        if isinstance(tool.get("strict"), bool):
            function["strict"] = tool["strict"]
        out.append({"type": "function", "function": function})
    return out


def _tool_choice(raw, tools: list[dict], payload: dict) -> None:
    if raw is None:
        return
    if not isinstance(raw, dict):
        _fail("tool_choice: expected an object")
    kind = raw.get("type")
    names = [t["function"]["name"] for t in tools]
    if kind == "auto":
        if tools:
            payload["tool_choice"] = "auto"
    elif kind == "none":
        payload["tool_choice"] = "none"
    elif kind == "any":
        if not tools:
            _fail("tool_choice 'any' needs at least one tool this model "
                  "can call")
        payload["tool_choice"] = "required"
    elif kind == "tool":
        name = raw.get("name")
        if name not in names:
            _fail(f"tool_choice names the tool {name!r}, which is not "
                  f"among the tools this model can call "
                  f"({', '.join(names) or 'none'})")
        payload["tool_choice"] = {"type": "function",
                                  "function": {"name": name}}
    else:
        _fail(f"tool_choice type {kind!r} is not supported "
              f"(auto, any, tool, none)")
    if raw.get("disable_parallel_tool_use") is True and tools:
        payload["parallel_tool_calls"] = False


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def to_openai(request, *, require_max_tokens: bool = True
              ) -> AnthropicTranslation:
    """Anthropic /v1/messages body -> OpenAI chat-completions payload.

    Raises AnthropicRequestError (400) for anything that cannot be served
    truthfully. count_tokens passes require_max_tokens=False: that
    endpoint takes the same body without it.
    """
    if not isinstance(request, dict):
        _fail("The request body must be a JSON object.")
    model = request.get("model")
    if not isinstance(model, str) or not model:
        _fail("model: Field required")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        _fail("messages: at least one message is required")
    notes: list[str] = []
    dropped: list[str] = []

    out: list[dict] = []
    system = _text_blocks(request.get("system"), "system")
    if system:
        out.append({"role": "system", "content": system})
    for i, message in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(message, dict):
            _fail(f"{where}: expected an object")
        role = message.get("role")
        if role == "user":
            out.extend(_user_message(message.get("content"), where))
        elif role == "assistant":
            out.append(_assistant_message(message.get("content"), where))
        elif role == "system":
            # Claude Code sends mid-conversation system messages; they
            # stay where they are (moving one would break the cached
            # prefix before it).
            text = _text_blocks(message.get("content"), where)
            if text:
                out.append({"role": "system", "content": text})
        else:
            _fail(f"{where}: role must be 'user', 'assistant' or "
                  f"'system', got {role!r}")

    payload: dict = {"model": model, "messages": out}

    max_tokens = request.get("max_tokens")
    if max_tokens is None:
        if require_max_tokens:
            _fail("max_tokens: Field required")
    elif not isinstance(max_tokens, int) or isinstance(max_tokens, bool) \
            or max_tokens < 1:
        _fail("max_tokens: must be a positive integer")
    else:
        payload["max_tokens"] = max_tokens

    tools = _tools(request.get("tools"), dropped)
    if tools:
        payload["tools"] = tools
    _tool_choice(request.get("tool_choice"), tools, payload)

    stop = request.get("stop_sequences")
    stop_sequences: list[str] = []
    if stop is not None:
        if not isinstance(stop, list) \
                or not all(isinstance(s, str) for s in stop):
            _fail("stop_sequences: expected a list of strings")
        stop_sequences = [s for s in stop if s]
        if stop_sequences:
            payload["stop"] = stop_sequences

    for key in ("temperature", "top_p", "top_k"):
        value = request.get(key)
        if value is None:
            continue
        if not _is_number(value):
            _fail(f"{key}: expected a number")
        payload[key] = value

    thinking = request.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            _fail("thinking: expected an object")
        kind = thinking.get("type")
        if kind == "enabled":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            if thinking.get("budget_tokens") is not None:
                notes.append("thinking.budget_tokens is not enforced: "
                             "local engines have no thinking budget")
        elif kind == "disabled":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif kind not in ("adaptive", "between_tools"):
            _fail(f"thinking type {kind!r} is not supported "
                  f"(enabled, disabled, adaptive, between_tools)")

    if out and out[-1]["role"] == "assistant":
        # A prefill: the reply must CONTINUE this message. vLLM and SGLang
        # do that with these two flags; other engines start a new turn.
        payload["continue_final_message"] = True
        payload["add_generation_prompt"] = False
        notes.append("assistant prefill: continue_final_message is "
                     "honoured by vLLM and SGLang only")

    if dropped:
        notes.append("not offered to the model (server-side or "
                     "Anthropic-defined tools): " + ", ".join(dropped))

    # Structured output: Anthropic's output_config.format is OpenAI's
    # response_format, which vLLM, SGLang and llama.cpp all enforce.
    output_config = request.get("output_config")
    fmt = output_config.get("format") \
        if isinstance(output_config, dict) else None
    if isinstance(fmt, dict):
        if fmt.get("type") == "json_schema" \
                and isinstance(fmt.get("schema"), dict):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": fmt.get("name") or "response",
                                "schema": fmt["schema"]}}
        elif fmt.get("type") not in (None, "text"):
            _fail(f"output_config.format type {fmt.get('type')!r} is not "
                  f"supported (json_schema is)")

    session_hint = None
    metadata = request.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("user_id"), str):
        session_hint = metadata["user_id"] or None

    return AnthropicTranslation(
        payload=payload, stream=request.get("stream") is True,
        stop_sequences=stop_sequences, dropped_tools=dropped, notes=notes,
        session_hint=session_hint)


# ---------------------------------------------------------------------------
# response: canonical -> Anthropic
# ---------------------------------------------------------------------------


def stop_reason_for(finish_reason: str | None, *, has_tool_calls: bool,
                    stop_sequence: str | None,
                    stop_sequences: list[str]) -> tuple[str | None, str | None]:
    """(stop_reason, stop_sequence) in Anthropic's vocabulary. None when
    the model server never said why it stopped."""
    if finish_reason == "tool_calls" or (
            has_tool_calls and finish_reason in (None, "stop")):
        return "tool_use", None
    if finish_reason == "length":
        return "max_tokens", None
    if finish_reason == "content_filter":
        return "refusal", None
    if finish_reason == "stop":
        if stop_sequence is not None and stop_sequence in stop_sequences:
            return "stop_sequence", stop_sequence
        return "end_turn", None
    return None, None


def anthropic_usage(usage: Usage) -> dict:
    """OpenAI usage -> Anthropic usage. prompt_tokens includes cache hits;
    Anthropic's input_tokens does not, so they are split apart. What the
    server did not report is null. cache_creation_input_tokens is always
    null: automatic prefix caching does not report writes."""
    prompt, cached = usage.prompt_tokens, usage.cached_tokens
    if prompt is not None and cached is not None and cached <= prompt:
        input_tokens = prompt - cached
    else:
        input_tokens = prompt
        if prompt is not None and cached is not None:
            cached = None       # a cache count above the prompt is noise
    return {
        "input_tokens": input_tokens,
        "output_tokens": usage.completion_tokens,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": None,
    }


def _tool_use_block(call: ToolCall) -> dict:
    if call.parsed is None:
        raise UnparseableToolCall(call)
    return {"type": "tool_use", "id": call.id, "name": call.name,
            "input": call.parsed}


def message_from_canonical(message: CanonicalMessage, *, message_id: str,
                           model: str,
                           stop_sequences: list[str] | None = None) -> dict:
    """One whole reply as an Anthropic message. Raises UnparseableToolCall
    when a tool call's arguments are not a JSON object."""
    content: list[dict] = []
    if message.reasoning:
        content.append({"type": "thinking", "thinking": message.reasoning,
                        "signature": ""})
    if message.content:
        content.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        content.append(_tool_use_block(call))
    stop_reason, stop_sequence = stop_reason_for(
        message.finish_reason, has_tool_calls=bool(message.tool_calls),
        stop_sequence=message.stop_sequence,
        stop_sequences=stop_sequences or [])
    return {
        "id": message_id, "type": "message", "role": "assistant",
        "model": model, "content": content,
        "stop_reason": stop_reason, "stop_sequence": stop_sequence,
        "usage": anthropic_usage(message.usage),
    }


class AnthropicStreamEncoder:
    """Canonical events -> Anthropic streaming events.

        start()            message_start
        feed(event) ...    content_block_start / _delta / _stop per block
        (Finish)           message_delta (stop_reason, usage), message_stop
        (StreamError)      error

    Blocks are strictly sequential, as Anthropic streams them: thinking,
    then text, then one tool_use block per call. A tool call arrives whole
    (the middleware holds it until it can be validated), so its block is
    start + one input_json_delta + stop.

    Usage: the prompt size is unknown until the model server reports it at
    the END of its stream, so message_start carries nulls and message_delta
    carries every count the server gave.
    """

    def __init__(self, *, message_id: str, model: str,
                 stop_sequences: list[str] | None = None):
        self._message_id = message_id
        self._model = model
        self._stop_sequences = stop_sequences or []
        self._index = -1
        self._open: str | None = None       # "thinking" | "text" | None
        self._tool_calls = 0
        self._closed = False                # terminal event sent
        # Set when the stream ended in an error event, whoever raised it
        # (an upstream failure, or a tool call this encoder refused).
        self.error_message: str | None = None

    @staticmethod
    def _event(name: str, body: dict) -> str:
        return sse_event({"type": name, **body}, event=name)

    def start(self) -> list[str]:
        return [self._event("message_start", {"message": {
            "id": self._message_id, "type": "message", "role": "assistant",
            "model": self._model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": anthropic_usage(Usage()),
        }})]

    @staticmethod
    def ping() -> str:
        return sse_event({"type": "ping"}, event="ping")

    def _close_block(self) -> list[str]:
        if self._open is None:
            return []
        self._open = None
        return [self._event("content_block_stop", {"index": self._index})]

    def _open_block(self, kind: str) -> list[str]:
        out = self._close_block()
        self._index += 1
        self._open = kind
        block = ({"type": "thinking", "thinking": "", "signature": ""}
                 if kind == "thinking" else {"type": "text", "text": ""})
        out.append(self._event("content_block_start", {
            "index": self._index, "content_block": block}))
        return out

    def _delta(self, delta: dict) -> str:
        return self._event("content_block_delta", {
            "index": self._index, "delta": delta})

    def feed(self, event) -> list[str]:
        if self._closed or isinstance(event, StreamStart):
            return []
        if isinstance(event, ReasoningDelta):
            out = [] if self._open == "thinking" \
                else self._open_block("thinking")
            out.append(self._delta({"type": "thinking_delta",
                                    "thinking": event.text}))
            return out
        if isinstance(event, TextDelta):
            out = [] if self._open == "text" else self._open_block("text")
            out.append(self._delta({"type": "text_delta",
                                    "text": event.text}))
            return out
        if isinstance(event, ToolCallEvent):
            call = event.call
            if call.parsed is None:
                return self.error(str(UnparseableToolCall(call)))
            out = self._close_block()
            self._index += 1
            self._tool_calls += 1
            out.append(self._event("content_block_start", {
                "index": self._index,
                "content_block": {"type": "tool_use", "id": call.id,
                                  "name": call.name, "input": {}}}))
            out.append(self._delta({"type": "input_json_delta",
                                    "partial_json": call.arguments}))
            out.append(self._event("content_block_stop",
                                   {"index": self._index}))
            return out
        if isinstance(event, Finish):
            out = self._close_block()
            stop_reason, stop_sequence = stop_reason_for(
                event.finish_reason, has_tool_calls=self._tool_calls > 0,
                stop_sequence=event.stop_sequence,
                stop_sequences=self._stop_sequences)
            out.append(self._event("message_delta", {
                "delta": {"stop_reason": stop_reason,
                          "stop_sequence": stop_sequence},
                "usage": anthropic_usage(event.usage)}))
            out.append(self._event("message_stop", {}))
            self._closed = True
            return out
        if isinstance(event, StreamError):
            return self.error(event.message)
        return []

    def error(self, message: str, error_type: str = "api_error") -> list[str]:
        """The stream's terminal error event. Nothing is sent after it."""
        if self._closed:
            return []
        self._closed = True
        self.error_message = message
        return [sse_event(error_body(500, message, error_type),
                          event="error")]


# ---------------------------------------------------------------------------
# upstream errors in Anthropic's words
# ---------------------------------------------------------------------------


def parse_context_overflow(upstream_message: str) -> dict | None:
    """What a model server's context-length refusal says, or None when the
    message is not one: {"limit", "prompt", "completion", "total"}, each an
    int or None when the message does not give it.

    vLLM and SGLang refuse a request whose prompt PLUS its max_tokens
    exceeds the context, and word it the same way as a prompt that is too
    long on its own. The numbers tell the two apart, which matters: the
    first is cured by asking for fewer output tokens, the second only by a
    shorter conversation.
    """
    import re
    text = upstream_message or ""
    lowered = text.lower()
    if "context length" not in lowered and "context window" not in lowered \
            and "exceeds the available context size" not in lowered \
            and "maximum allowed length" not in lowered:
        return None

    def first(*patterns: str) -> int | None:
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                return int(match.group(1))
        return None

    return {
        "limit": first(r"maximum context length (?:is|of) (\d+)",
                       r"context (?:length|window|size) (?:is|of) (\d+)",
                       r"maximum allowed length \(?(\d+)"),
        "prompt": first(r"(\d+) (?:tokens? )?in the messages",
                        r"(\d+) tokens? from the input",
                        r"at least (\d+) input tokens",
                        r"(\d+) input tokens",
                        r"input length \(?(\d+)",
                        r"prompt (?:contains|has|is) (?:at least )?(\d+)"),
        "completion": first(r"(\d+) (?:tokens? )?in the completion",
                            r"(\d+) tokens? for the completion"),
        "total": first(r"you requested (?:a total of )?(\d+)",
                       r"request(?:ed| has) (\d+) tokens"),
    }


def context_overflow_message(upstream_message: str) -> str | None:
    """Anthropic's "prompt is too long" wording for a model server's
    context-length refusal, or None when the message is not one.

    Clients (Claude Code among them) recognise that phrase and offer to
    compact the conversation; the raw vLLM sentence means the same thing
    but nothing downstream knows it. N is the prompt's own size when the
    server gave it and it exceeds the limit; otherwise the total the
    server counted (prompt plus requested output). Numbers appear only
    when the server's message carried them.
    """
    if (upstream_message or "").startswith("prompt is too long"):
        return upstream_message         # those words already, and what to do
    found = parse_context_overflow(upstream_message)
    if found is None:
        return None
    limit, prompt, total = found["limit"], found["prompt"], found["total"]
    size = prompt if (prompt is not None and limit is not None
                      and prompt > limit) else (total or prompt)
    if limit is not None and size is not None:
        return f"prompt is too long: {size} tokens > {limit} maximum"
    return f"prompt is too long: {(upstream_message or '').strip()[:300]}"
