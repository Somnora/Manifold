"""OpenAI Responses API <-> OpenAI chat completions (Phase 116).

POST /v1/responses is what Codex CLI and the OpenAI Agents SDK speak. Local
engines serve chat completions, so the gateway translates both ways:

    request    to_openai(body, previous_messages=...)   -> chat payload
    response   response_from_canonical()                -> Response object
               ResponsesStreamEncoder                   -> response.* events

A conversation continued with previous_response_id is rebuilt from the
gateway's own short-lived store (gateway_router owns the SQLite side); this
module only says which chat messages a request adds, and takes the stored
ones back in as `previous_messages`.

Fidelity rules (the long form is in DECISIONS.md):

    - `instructions` is the system message of THIS request. It is not
      inherited through previous_response_id (OpenAI's rule too).
    - Only function tools can be offered to a local model. Built-in tools
      (web_search, file_search, code_interpreter, local_shell, custom
      grammars) are left out and NAMED in `dropped_tools`; an input item
      this module cannot represent is a 400, never a silent drop.
    - `usage` is present only when the model server reported both the
      prompt and the completion count; the cached-token detail only when
      it reported that too. Absent beats a zero that means "unknown".
    - A function call's arguments stay a string, exactly as the Responses
      API defines them. A string the model got wrong is passed on as it is.
"""

from __future__ import annotations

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
# request: Responses -> chat
# ---------------------------------------------------------------------------


class ResponsesRequestError(ValueError):
    """The request cannot be served as asked. Goes back in OpenAI's error
    envelope with this status, code and param."""

    def __init__(self, message: str, *, status: int = 400,
                 code: str = "invalid_request", param: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.param = param


@dataclass
class ResponsesTranslation:
    payload: dict                    # chat payload, no "stream" key
    stream: bool
    store: bool
    new_messages: list[dict]         # this request's input, as chat messages
    echo: dict                       # request fields the Response repeats
    dropped_tools: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    cache_key: str | None = None     # prompt_cache_key, for replica affinity
    # function name -> the namespace it was declared in (Codex groups MCP
    # tools, and newer builds every function tool, under namespaces).
    namespaces: dict[str, str] = field(default_factory=dict)


def _fail(message: str, *, param: str | None = None,
          code: str = "invalid_request"):
    raise ResponsesRequestError(message, param=param, code=code)


def _image_part(part: dict, where: str) -> dict:
    url = part.get("image_url")
    if isinstance(url, dict):          # tolerate the chat-style nesting
        url = url.get("url")
    if not isinstance(url, str) or not url:
        _fail(f"{where}: input_image needs an image_url (a file_id cannot "
              f"be resolved by a local model server)", param="input")
    return {"type": "image_url", "image_url": {"url": url}}


def _content_parts(content, where: str) -> list[dict]:
    """A message item's content -> chat text/image parts."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        _fail(f"{where}: content must be a string or a list of parts",
              param="input")
    parts: list[dict] = []
    for i, part in enumerate(content):
        here = f"{where}.content[{i}]"
        if not isinstance(part, dict):
            _fail(f"{here}: content parts must be objects", param="input")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text",
                    "reasoning_text"):
            if not isinstance(part.get("text"), str):
                _fail(f"{here}: {kind} needs a text string", param="input")
            parts.append({"type": "text", "text": part["text"]})
        elif kind == "refusal":
            if isinstance(part.get("refusal"), str):
                parts.append({"type": "text", "text": part["refusal"]})
        elif kind == "input_image":
            parts.append(_image_part(part, here))
        else:
            _fail(f"{here}: content part type {kind!r} is not supported by "
                  f"locally served models", param="input")
    return parts


def _as_content(parts: list[dict], joiner: str):
    if all(p["type"] == "text" for p in parts):
        return joiner.join(p["text"] for p in parts)
    return parts


def _reasoning_text(item: dict) -> str:
    texts: list[str] = []
    for key in ("content", "summary"):
        for part in item.get(key) or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str) \
                    and part["text"]:
                texts.append(part["text"])
        if texts:
            break                    # the full text wins over its summary
    return "\n\n".join(texts)


def _input_messages(raw_input) -> list[dict]:
    """`input` -> chat messages, in order. system and developer messages
    become system messages where they stand."""
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        _fail("input: expected a string or a list of input items",
              param="input")
    out: list[dict] = []
    pending_reasoning: list[str] = []
    # Images returned by tool calls, waiting for the run of tool messages
    # to end: a user message between two tool results of one parallel call
    # is something strict chat templates reject.
    deferred_images: list[dict] = []

    def assistant() -> dict:
        """The assistant message function calls and reasoning attach to:
        the one being built, or a new one."""
        if out and out[-1]["role"] == "assistant" \
                and out[-1].get("_open"):
            return out[-1]
        message = {"role": "assistant", "content": None, "_open": True}
        out.append(message)
        return message

    def attach_reasoning(message: dict) -> None:
        if pending_reasoning:
            text = "\n\n".join(pending_reasoning)
            existing = message.get("reasoning_content")
            message["reasoning_content"] = (
                f"{existing}\n\n{text}" if existing else text)
            pending_reasoning.clear()

    def close() -> None:
        if out and out[-1].get("_open"):
            out[-1].pop("_open")

    def flush_images() -> None:
        if deferred_images:
            out.append({"role": "user", "content": list(deferred_images)})
            deferred_images.clear()

    def new_turn() -> None:
        """Something that is not the assistant speaking: reasoning that
        was never followed by assistant output belongs to no later turn
        (an interrupted turn leaves exactly that behind)."""
        close()
        pending_reasoning.clear()

    for i, item in enumerate(raw_input):
        where = f"input[{i}]"
        if not isinstance(item, dict):
            _fail(f"{where}: input items must be objects", param="input")
        kind = item.get("type")
        if kind is None and "role" in item:
            kind = "message"
        if kind == "message":
            role = item.get("role")
            parts = _content_parts(item.get("content"), where)
            if role in ("system", "developer"):
                text = _as_content(
                    [p for p in parts if p["type"] == "text"], "\n\n")
                flush_images()
                new_turn()
                if text:
                    out.append({"role": "system", "content": text})
            elif role == "user":
                flush_images()
                new_turn()
                out.append({"role": "user",
                            "content": _as_content(parts, "\n\n")})
            elif role == "assistant":
                flush_images()
                message = assistant()
                text = "".join(p["text"] for p in parts
                               if p["type"] == "text")
                message["content"] = (
                    (message["content"] or "") + text
                    if (message["content"] or text) else message["content"])
                attach_reasoning(message)
            else:
                _fail(f"{where}: role {role!r} is not supported",
                      param="input")
        elif kind == "function_call":
            name, call_id = item.get("name"), item.get("call_id")
            if not isinstance(name, str) or not name \
                    or not isinstance(call_id, str) or not call_id:
                _fail(f"{where}: function_call needs a name and a call_id",
                      param="input")
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                _fail(f"{where}: function_call arguments must be a JSON "
                      f"string", param="input")
            flush_images()
            message = assistant()
            attach_reasoning(message)
            message.setdefault("tool_calls", []).append({
                "id": call_id, "type": "function",
                "function": {"name": name, "arguments": arguments}})
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                _fail(f"{where}: function_call_output needs a call_id",
                      param="input")
            new_turn()
            output = item.get("output")
            images: list[dict] = []
            if isinstance(output, str):
                text = output
            elif isinstance(output, list):
                parts = _content_parts(output, where)
                text = "\n".join(p["text"] for p in parts
                                 if p["type"] == "text")
                images = [p for p in parts if p["type"] != "text"]
            else:
                _fail(f"{where}: function_call_output needs an output "
                      f"string", param="input")
            out.append({"role": "tool", "tool_call_id": call_id,
                        "content": text})
            if images:
                # A tool message is text; the image goes to a user message
                # after the tool results, the only place a template can
                # render it.
                deferred_images.append(
                    {"type": "text",
                     "text": f"Image returned by tool call {call_id}:"})
                deferred_images.extend(images)
        elif kind == "reasoning":
            text = _reasoning_text(item)
            if text:
                flush_images()
                close()
                pending_reasoning.append(text)
        else:
            _fail(f"{where}: input item type {kind!r} is not supported by "
                  f"this gateway (send messages, function_call and "
                  f"function_call_output items)", param="input")
    flush_images()
    close()
    for message in out:
        if message["role"] == "assistant" and not message.get("tool_calls") \
                and message["content"] is None:
            message["content"] = ""
    return out


def _function_tool(tool: dict, where: str) -> dict:
    name = tool.get("name")
    if not isinstance(name, str) or not name:
        _fail(f"{where}: a function tool needs a name", param="tools")
    function: dict = {"name": name}
    if isinstance(tool.get("description"), str):
        function["description"] = tool["description"]
    parameters = tool.get("parameters")
    function["parameters"] = parameters if isinstance(parameters, dict) \
        else {"type": "object", "properties": {}}
    return {"type": "function", "function": function}


def _tools(raw, dropped: list[str],
           namespaces: dict[str, str]) -> list[dict]:
    """Responses tools -> chat function tools.

    Function tools carry over. A `namespace` entry is a GROUP of tools the
    client runs itself (Codex sends each MCP server's tools that way, and
    newer builds every function tool): its function members are offered to
    the model like any other, and `namespaces` remembers which namespace
    each came from so the call can be handed back with it. Everything else
    (hosted tools, custom grammars) cannot be offered to a local model and
    is named in `dropped`.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        _fail("tools: expected a list", param="tools")
    out: list[dict] = []
    seen: set[str] = set()

    def offer(tool: dict, where: str, namespace: str | None) -> None:
        converted = _function_tool(tool, where)
        name = converted["function"]["name"]
        if name in seen:
            # Two tools the model could not tell apart by name.
            dropped.append(f"{namespace}/{name}" if namespace else name)
            return
        seen.add(name)
        if namespace:
            namespaces[name] = namespace
        out.append(converted)

    for i, tool in enumerate(raw):
        if not isinstance(tool, dict):
            _fail(f"tools[{i}]: expected an object", param="tools")
        kind = tool.get("type")
        if kind == "function":
            offer(tool, f"tools[{i}]", None)
        elif kind == "namespace" and isinstance(tool.get("tools"), list):
            namespace = tool.get("name")
            namespace = namespace if isinstance(namespace, str) else ""
            for j, member in enumerate(tool["tools"]):
                where = f"tools[{i}].tools[{j}]"
                if isinstance(member, dict) \
                        and member.get("type") == "function":
                    offer(member, where, namespace or None)
                else:
                    member_kind = member.get("type") \
                        if isinstance(member, dict) else None
                    dropped.append(f"{namespace}/{member_kind or where}")
        else:
            dropped.append(str(kind or tool.get("name") or f"tools[{i}]"))
    return out


def _tool_choice(raw, tools: list[dict], payload: dict) -> None:
    if raw is None:
        return
    names = [t["function"]["name"] for t in tools]
    if raw in ("auto", "none", "required"):
        if raw == "required" and not tools:
            _fail("tool_choice 'required' needs at least one function tool "
                  "this model can call", param="tool_choice")
        if raw != "auto" or tools:
            payload["tool_choice"] = raw
        return
    if isinstance(raw, dict) and raw.get("type") == "function":
        name = raw.get("name")
        if name not in names:
            _fail(f"tool_choice names the function {name!r}, which is not "
                  f"among the tools this model can call "
                  f"({', '.join(names) or 'none'})", param="tool_choice")
        payload["tool_choice"] = {"type": "function",
                                  "function": {"name": name}}
        return
    _fail("tool_choice must be 'auto', 'none', 'required' or "
          "{type: 'function', name: ...}", param="tool_choice")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def to_openai(request, *, previous_messages: list[dict] | None = None
              ) -> ResponsesTranslation:
    """Responses API body -> chat-completions payload.

    previous_messages: the stored conversation behind
    previous_response_id (chat messages, no system message), or None.
    """
    if not isinstance(request, dict):
        _fail("The request body must be a JSON object.")
    model = request.get("model")
    if not isinstance(model, str) or not model:
        _fail("model is required", param="model")
    if request.get("input") is None:
        _fail("input is required", param="input")
    if request.get("background") is True:
        _fail("background responses are not supported by this gateway",
              param="background")
    for unsupported in ("conversation", "prompt"):
        if request.get(unsupported) is not None:
            _fail(f"`{unsupported}` is not supported by this gateway; send "
                  f"the input items (or previous_response_id) instead",
                  param=unsupported)
    notes: list[str] = []
    dropped: list[str] = []

    instructions = request.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        _fail("instructions must be a string", param="instructions")
    new_messages = _input_messages(request["input"])
    # The conversation, as it is stored: system/developer messages from
    # `input` are part of it and survive previous_response_id; the
    # top-level `instructions` are not (OpenAI's rule). For the model, the
    # system messages that OPEN the conversation are merged with the
    # instructions into one system message, because several chat templates
    # accept a system message only in first position. One that arrives
    # later stays where it is.
    conversation = list(previous_messages or []) + new_messages
    lead = 0
    while lead < len(conversation) \
            and conversation[lead].get("role") == "system":
        lead += 1
    system = "\n\n".join(
        ([instructions] if instructions else [])
        + [m["content"] for m in conversation[:lead]
           if isinstance(m.get("content"), str) and m["content"]])
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(conversation[lead:])
    payload: dict = {"model": model, "messages": messages}

    max_output = request.get("max_output_tokens")
    if max_output is not None:
        if not isinstance(max_output, int) or isinstance(max_output, bool) \
                or max_output < 1:
            _fail("max_output_tokens must be a positive integer",
                  param="max_output_tokens")
        payload["max_tokens"] = max_output

    namespaces: dict[str, str] = {}
    tools = _tools(request.get("tools"), dropped, namespaces)
    if tools:
        payload["tools"] = tools
    _tool_choice(request.get("tool_choice"), tools, payload)
    parallel = request.get("parallel_tool_calls")
    if isinstance(parallel, bool) and tools:
        payload["parallel_tool_calls"] = parallel

    for key in ("temperature", "top_p"):
        value = request.get(key)
        if value is None:
            continue
        if not _is_number(value):
            _fail(f"{key} must be a number", param=key)
        payload[key] = value

    text = request.get("text")
    fmt = text.get("format") if isinstance(text, dict) else None
    if isinstance(fmt, dict):
        kind = fmt.get("type")
        if kind == "json_object":
            payload["response_format"] = {"type": "json_object"}
        elif kind == "json_schema":
            if not isinstance(fmt.get("schema"), dict):
                _fail("text.format json_schema needs a schema",
                      param="text")
            schema: dict = {"name": fmt.get("name") or "response",
                            "schema": fmt["schema"]}
            if isinstance(fmt.get("strict"), bool):
                schema["strict"] = fmt["strict"]
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": schema}
        elif kind not in (None, "text"):
            _fail(f"text.format type {kind!r} is not supported",
                  param="text")

    reasoning = request.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if isinstance(effort, str) and effort:
        payload["reasoning_effort"] = effort
        notes.append("reasoning.effort is passed as reasoning_effort; "
                     "engines and models that have no such control ignore it")

    if dropped:
        notes.append("not offered to the model (hosted tools and custom "
                     "grammars a local server cannot run, or a second tool "
                     "with a name already taken): " + ", ".join(dropped))

    store = request.get("store")
    cache_key = request.get("prompt_cache_key")
    echo = {
        "instructions": instructions,
        "max_output_tokens": payload.get("max_tokens"),
        "parallel_tool_calls": parallel if isinstance(parallel, bool) else True,
        "previous_response_id": request.get("previous_response_id")
        if isinstance(request.get("previous_response_id"), str) else None,
        "reasoning": {"effort": effort if isinstance(effort, str) else None,
                      "summary": None},
        "temperature": payload.get("temperature"),
        "top_p": payload.get("top_p"),
        "text": {"format": fmt if isinstance(fmt, dict) else {"type": "text"}},
        "tool_choice": request.get("tool_choice")
        if request.get("tool_choice") is not None else "auto",
        "tools": [t for t in request.get("tools") or []
                  if isinstance(t, dict)
                  and t.get("type") in ("function", "namespace")],
        "_namespaces": namespaces,
        "metadata": request.get("metadata")
        if isinstance(request.get("metadata"), dict) else {},
    }
    return ResponsesTranslation(
        payload=payload, stream=request.get("stream") is True,
        store=store is not False, new_messages=new_messages, echo=echo,
        dropped_tools=dropped, notes=notes,
        cache_key=cache_key if isinstance(cache_key, str) and cache_key
        else None, namespaces=namespaces)


# ---------------------------------------------------------------------------
# response: canonical -> Responses
# ---------------------------------------------------------------------------


def responses_usage(usage: Usage) -> dict | None:
    """The Response `usage` object, or None when the model server did not
    report both sides. The detail objects appear only when the server
    reported them: a cached_tokens of 0 would claim a cache miss nobody
    measured."""
    if usage.prompt_tokens is None or usage.completion_tokens is None:
        return None
    out: dict = {"input_tokens": usage.prompt_tokens}
    if usage.cached_tokens is not None:
        out["input_tokens_details"] = {"cached_tokens": usage.cached_tokens}
    out["output_tokens"] = usage.completion_tokens
    if usage.reasoning_tokens is not None:
        out["output_tokens_details"] = {
            "reasoning_tokens": usage.reasoning_tokens}
    out["total_tokens"] = usage.prompt_tokens + usage.completion_tokens
    return out


def _status_for(finish_reason: str | None) -> tuple[str, dict | None]:
    if finish_reason == "length":
        return "incomplete", {"reason": "max_output_tokens"}
    if finish_reason == "content_filter":
        return "incomplete", {"reason": "content_filter"}
    return "completed", None


def _item_id(prefix: str, response_id: str, n: int) -> str:
    tail = response_id[5:] if response_id.startswith("resp_") else response_id
    return f"{prefix}_{tail}_{n}"


def _reasoning_item(item_id: str, text: str) -> dict:
    return {"type": "reasoning", "id": item_id, "summary": [],
            "content": [{"type": "reasoning_text", "text": text}]}


def _text_part(text: str) -> dict:
    return {"type": "output_text", "text": text, "annotations": [],
            "logprobs": []}


def _message_item(item_id: str, text: str, status: str) -> dict:
    return {"type": "message", "id": item_id, "status": status,
            "role": "assistant",
            "content": [_text_part(text)] if status != "in_progress" else []}


def _call_item(item_id: str, call: ToolCall, status: str,
               namespaces: dict | None = None) -> dict:
    item = {"type": "function_call", "id": item_id, "call_id": call.id,
            "name": call.name,
            "arguments": call.arguments if status != "in_progress" else "",
            "status": status}
    namespace = (namespaces or {}).get(call.name)
    if namespace:
        item["namespace"] = namespace
    return item


def response_object(*, response_id: str, created_at: int, model: str,
                    status: str, output: list[dict], usage: Usage,
                    echo: dict, store: bool,
                    incomplete_details: dict | None = None,
                    error: dict | None = None) -> dict:
    return {
        "id": response_id, "object": "response", "created_at": created_at,
        "status": status, "error": error,
        "incomplete_details": incomplete_details,
        "instructions": echo.get("instructions"),
        "max_output_tokens": echo.get("max_output_tokens"),
        "model": model, "output": output,
        "parallel_tool_calls": echo.get("parallel_tool_calls", True),
        "previous_response_id": echo.get("previous_response_id"),
        "reasoning": echo.get("reasoning")
        or {"effort": None, "summary": None},
        "store": store,
        "temperature": echo.get("temperature"),
        "text": echo.get("text") or {"format": {"type": "text"}},
        "tool_choice": echo.get("tool_choice", "auto"),
        "tools": echo.get("tools") or [],
        "top_p": echo.get("top_p"),
        "truncation": "disabled",
        "usage": responses_usage(usage),
        "metadata": echo.get("metadata") or {},
    }


def response_from_canonical(message: CanonicalMessage, *, response_id: str,
                            created_at: int, model: str, echo: dict,
                            store: bool) -> dict:
    """One whole reply as a Response object: a reasoning item (when the
    model thought), a message item (when it wrote), one function_call item
    per tool call, in that order."""
    output: list[dict] = []
    n = 0
    if message.reasoning:
        output.append(_reasoning_item(_item_id("rs", response_id, n),
                                      message.reasoning))
        n += 1
    if message.content:
        output.append(_message_item(_item_id("msg", response_id, n),
                                    message.content, "completed"))
        n += 1
    for call in message.tool_calls:
        output.append(_call_item(_item_id("fc", response_id, n), call,
                                 "completed", echo.get("_namespaces")))
        n += 1
    status, incomplete = _status_for(message.finish_reason)
    return response_object(
        response_id=response_id, created_at=created_at, model=model,
        status=status, output=output, usage=message.usage, echo=echo,
        store=store, incomplete_details=incomplete)


class ResponsesStreamEncoder:
    """Canonical events -> Responses API streaming events.

        start()        response.created, response.in_progress
        reasoning      output_item.added, reasoning_text.delta ...,
                       reasoning_text.done, output_item.done
        text           output_item.added, content_part.added,
                       output_text.delta ..., output_text.done,
                       content_part.done, output_item.done
        tool call      output_item.added, function_call_arguments.delta,
                       function_call_arguments.done, output_item.done
        (Finish)       response.completed | response.incomplete
        (StreamError)  response.failed

    Every event carries `type` and an increasing `sequence_number`. Each
    output_item.done carries the COMPLETE item: Codex acts on those, not
    on the deltas. `final` holds the terminal Response object once sent.
    """

    def __init__(self, *, response_id: str, created_at: int, model: str,
                 echo: dict, store: bool):
        self._response_id = response_id
        self._created_at = created_at
        self._model = model
        self._echo = echo
        self._store = store
        self._seq = 0
        self._output: list[dict] = []
        self._open: dict | None = None      # {"kind", "id", "text"}
        self._closed = False
        self.final: dict | None = None

    def _event(self, name: str, body: dict) -> str:
        event = sse_event({"type": name, "sequence_number": self._seq,
                           **body}, event=name)
        self._seq += 1
        return event

    def _response(self, status: str, *, usage: Usage = Usage(),
                  incomplete: dict | None = None,
                  error: dict | None = None) -> dict:
        return response_object(
            response_id=self._response_id, created_at=self._created_at,
            model=self._model, status=status, output=list(self._output),
            usage=usage, echo=self._echo, store=self._store,
            incomplete_details=incomplete, error=error)

    def start(self) -> list[str]:
        response = self._response("in_progress")
        return [self._event("response.created", {"response": response}),
                self._event("response.in_progress", {"response": response})]

    def _next_id(self, prefix: str) -> str:
        return _item_id(prefix, self._response_id, len(self._output))

    def _close_item(self) -> list[str]:
        item = self._open
        if item is None:
            return []
        self._open = None
        index = len(self._output)
        if item["kind"] == "reasoning":
            done = _reasoning_item(item["id"], item["text"])
            self._output.append(done)
            return [
                self._event("response.reasoning_text.done", {
                    "item_id": item["id"], "output_index": index,
                    "content_index": 0, "text": item["text"]}),
                self._event("response.output_item.done", {
                    "output_index": index, "item": done}),
            ]
        done = _message_item(item["id"], item["text"], "completed")
        self._output.append(done)
        return [
            self._event("response.output_text.done", {
                "item_id": item["id"], "output_index": index,
                "content_index": 0, "text": item["text"], "logprobs": []}),
            self._event("response.content_part.done", {
                "item_id": item["id"], "output_index": index,
                "content_index": 0, "part": _text_part(item["text"])}),
            self._event("response.output_item.done", {
                "output_index": index, "item": done}),
        ]

    def _open_item(self, kind: str) -> list[str]:
        out = self._close_item()
        index = len(self._output)
        if kind == "reasoning":
            item_id = self._next_id("rs")
            added = {"type": "reasoning", "id": item_id, "summary": [],
                     "content": []}
            out.append(self._event("response.output_item.added", {
                "output_index": index, "item": added}))
        else:
            item_id = self._next_id("msg")
            out.append(self._event("response.output_item.added", {
                "output_index": index,
                "item": _message_item(item_id, "", "in_progress")}))
            out.append(self._event("response.content_part.added", {
                "item_id": item_id, "output_index": index,
                "content_index": 0, "part": _text_part("")}))
        self._open = {"kind": kind, "id": item_id, "text": ""}
        return out

    def feed(self, event) -> list[str]:
        if self._closed or isinstance(event, StreamStart):
            return []
        if isinstance(event, ReasoningDelta):
            out = [] if self._open and self._open["kind"] == "reasoning" \
                else self._open_item("reasoning")
            self._open["text"] += event.text
            out.append(self._event("response.reasoning_text.delta", {
                "item_id": self._open["id"],
                "output_index": len(self._output), "content_index": 0,
                "delta": event.text}))
            return out
        if isinstance(event, TextDelta):
            out = [] if self._open and self._open["kind"] == "text" \
                else self._open_item("text")
            self._open["text"] += event.text
            out.append(self._event("response.output_text.delta", {
                "item_id": self._open["id"],
                "output_index": len(self._output), "content_index": 0,
                "delta": event.text, "logprobs": []}))
            return out
        if isinstance(event, ToolCallEvent):
            call = event.call
            out = self._close_item()
            index = len(self._output)
            item_id = self._next_id("fc")
            out.append(self._event("response.output_item.added", {
                "output_index": index,
                "item": _call_item(item_id, call, "in_progress",
                                   self._echo.get("_namespaces"))}))
            out.append(self._event("response.function_call_arguments.delta", {
                "item_id": item_id, "output_index": index,
                "delta": call.arguments}))
            out.append(self._event("response.function_call_arguments.done", {
                "item_id": item_id, "output_index": index,
                "name": call.name, "arguments": call.arguments}))
            done = _call_item(item_id, call, "completed",
                              self._echo.get("_namespaces"))
            self._output.append(done)
            out.append(self._event("response.output_item.done", {
                "output_index": index, "item": done}))
            return out
        if isinstance(event, Finish):
            out = self._close_item()
            status, incomplete = _status_for(event.finish_reason)
            self.final = self._response(status, usage=event.usage,
                                        incomplete=incomplete)
            out.append(self._event(f"response.{status}",
                                   {"response": self.final}))
            self._closed = True
            return out
        if isinstance(event, StreamError):
            return self.error(event.message)
        return []

    def error(self, message: str, code: str = "server_error") -> list[str]:
        """The stream's terminal failure. Items already finished stay in
        the failed response's output; nothing is sent after it."""
        if self._closed:
            return []
        out = self._close_item()
        self._closed = True
        self.final = self._response(
            "failed", error={"code": code, "message": message})
        out.append(self._event("response.failed", {"response": self.final}))
        return out
