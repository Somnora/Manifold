"""ModelClient: talk to a model served ON an instance (e.g. by vllm-serve).

Same seam pattern as SidecarClient: an interface with a real implementation
that rides an SSH local port forward on the managed connection, and a mock
for tests/mock mode. The served model's API (an OpenAI-compatible server)
listens on 127.0.0.1 on the instance - the dispatcher publishes template
ports loopback-only - so the ONLY path to it is the managed connection.
Nothing new listens anywhere.

    client (chat panel, /v1 gateway, Autopilot, subagents)
        -> backend
        -> pooled tunnel on the managed connection   (connections.TunnelPool)
        -> 127.0.0.1:<port> on the instance          (the model server)

Phase 116: the tunnel and its HTTP client are pooled per (instance, port)
instead of being opened and closed around every call, and the interface
grew the calls the gateway needs: embeddings, token counting, the server's
own /metrics page, and runtime LoRA loading.

Streaming contract, for every client in the codebase that yields a chat
stream (this one, brains.ExternalBrainClient, the subagent engine): each
yielded string is ONE whole SSE event and ends with a blank line. See
sse_events.
"""

from __future__ import annotations

import abc
import asyncio
import contextvars
import hashlib
import json
import time
from typing import AsyncIterator, Callable

import asyncssh
import httpx

from .connections import TunnelPool, TunnelUnavailable
from .distill import demo_answer
from .gateway_middleware import estimate_tokens, sse_data
from .loras import path_for_this_load


class ModelClientError(Exception):
    """A model server could not be reached, or answered with an error.

    status: the HTTP status the SERVER answered with, or None when there
    was no answer (no tunnel, a timeout, a dropped connection). body: the
    server's response text, so a caller can relay its own words.
    unreachable: True only when the request provably never reached the
    server (no SSH session, the connect itself failed). A request that was
    sent and then timed out or lost its connection may have run, so it is
    NOT unreachable, and nobody may replay it on the strength of this
    error.
    """

    def __init__(self, message: str, *, status: int | None = None,
                 body: str | None = None, unreachable: bool = False):
        super().__init__(message)
        self.status = status
        self.body = body
        self.unreachable = unreachable


def refuse_half(body) -> None:
    """Raises for a completion, or a chunk of one, that the server ended
    before it was finished. vLLM and SGLang do so when they are stopped: they
    answer 200 with the half that they have and `finish_reason: "abort"`. For
    the caller that is a connection that broke in the middle of the answer."""
    choices = body.get("choices") if isinstance(body, dict) else None
    if isinstance(choices, list) and any(
            isinstance(c, dict) and c.get("finish_reason") == "abort"
            for c in choices):
        raise ModelClientError(
            "the model server ended its answer before it was finished, as it "
            "does when it is being stopped")


def never_reached(exc: Exception) -> bool:
    """Whether an httpx failure happened before any request was sent."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout,
                            httpx.PoolTimeout))


def upstream_error_message(body: str | None) -> str | None:
    """The human message inside a model server's error body, or None when
    there is no body to read. OpenAI-style servers answer
    {"error": {"message": ...}}; some answer {"message": ...},
    {"detail": ...} or {"error": "..."}; anything else is returned as the
    text it is."""
    if not body or not body.strip():
        return None
    from app.safe_json import safe_json_loads

    try:
        data = safe_json_loads(body)
    except (ValueError, RecursionError):
        # RecursionError: a body nested too deep for json (Phase 119
        # review round 4); read like any other body that is not JSON.
        return body.strip()
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str) and error:
            return error
        for key in ("message", "detail", "error_message"):
            if isinstance(data.get(key), str) and data[key]:
                return data[key]
    return body.strip()


def window_of(entry: dict) -> int | None:
    """How many tokens a model reads, in the words of the server that lists it, or
    None. vLLM and SGLang say it as max_model_len, llama-server in `meta`: there it
    is what one of its slots takes."""
    meta = entry.get("meta")
    for said in (*(entry.get(key) for key in ("max_model_len", "context_length",
                                              "max_context_length", "n_ctx")),
                 meta.get("n_ctx") if isinstance(meta, dict) else None):
        # More than SQLite's largest number is no count.
        if type(said) is int and 0 < said < 2 ** 63:
            return said
    return None


def served_models(info) -> list[tuple[str, str | None]] | None:
    """What a server's GET /v1/models body says it answers to, as
    (id, parent) pairs in the server's order. parent is the base model's id
    for a LoRA adapter (vLLM and SGLang both report it) and None for a base
    model. Returns None when the body is not a model list at all: "we could
    not tell" is not "serves nothing"."""
    data = info.get("data") if isinstance(info, dict) else None
    if not isinstance(data, list):
        return None
    out: list[tuple[str, str | None]] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        parent = entry.get("parent")
        out.append((model_id,
                    parent if isinstance(parent, str) and parent else None))
    return out


def engine_hint(info) -> str | None:
    """Which engine a server says it is, from the `owned_by` of its
    /v1/models entries: "vllm" or "sglang" (both stamp their own name
    there), else None. Used only where the template cannot say (a
    hand-registered server, a custom template)."""
    data = info.get("data") if isinstance(info, dict) else None
    for entry in data if isinstance(data, list) else []:
        owner = entry.get("owned_by") if isinstance(entry, dict) else None
        if isinstance(owner, str) and owner.lower() in ("vllm", "sglang"):
            return owner.lower()
    return None


async def sse_lines(response) -> AsyncIterator[str]:
    """The lines of a streamed HTTP body, split at LF (or CRLF) ONLY.

    httpx's own aiter_lines() uses str.splitlines(), which also breaks at
    U+2028, U+2029 and U+0085. Those are legal unescaped inside a JSON
    string and model servers write them raw, so a streamed chunk carrying
    one was cut in two, stopped being JSON, and vanished: text lost, or a
    fragment of a tool call's arguments silently missing. SSE itself ends
    lines only at CR, LF or CRLF. Bytes are split before decoding, so a
    multi-byte character is never cut either.
    """
    buffer = b""
    async for chunk in response.aiter_bytes():
        buffer += chunk
        while True:
            cut = buffer.find(b"\n")
            if cut < 0:
                break
            line, buffer = buffer[:cut], buffer[cut + 1:]
            yield line.rstrip(b"\r").decode("utf-8", errors="replace")
    if buffer:
        yield buffer.rstrip(b"\r").decode("utf-8", errors="replace")


async def sse_events(lines) -> AsyncIterator[str]:
    """Regroup a stream of lines into whole Server-Sent Events.

    `lines` yields the lines of an SSE body without their line endings (use
    sse_lines, not httpx's aiter_lines). Each yielded string is one complete event:
    its field lines joined by "\n", then the blank line that ends it. An
    event the server never terminated (the stream just stopped) is still
    yielded, terminated. Blank runs between events yield nothing.
    """
    fields: list[str] = []
    async for line in lines:
        line = line.rstrip("\r\n")
        if line:
            fields.append(line)
        elif fields:
            yield "\n".join(fields) + "\n\n"
            fields = []
    if fields:
        yield "\n".join(fields) + "\n\n"


async def answer_events(response) -> AsyncIterator[str]:
    """The whole events of a streamed completion. One that says the server
    ended its answer early raises (refuse_half)."""
    from app.safe_json import safe_json_loads

    async for event in sse_events(sse_lines(response)):
        if '"abort"' in event:              # hardly ever, so only then read
            try:
                refuse_half(safe_json_loads(sse_data(event) or ""))
            except (ValueError, RecursionError):
                pass                        # not JSON: the reader's to judge
        yield event


# Engines whose servers can load a LoRA adapter while running. llama.cpp
# can only rescale adapters it was started with.
LORA_ENGINES = ("vllm", "sglang")

# SGLang (1.0+) only serves its LoRA endpoints to a caller holding the
# server's admin key, and refuses them outright when started without one.
# sglang-serve starts the server with this value. It is NOT a secret: the
# server listens on the instance's loopback only, and the one path to it is
# the managed SSH connection, which is the actual access control.
SGLANG_ADMIN_KEY = "manifold-loopback"

LORA_TIMEOUT_SECONDS = 180.0      # reading adapter weights off disk
# A connection that closes this soon after the request went out, on a port
# the instance now refuses, is a server that was already down.
FAST_FAIL_SECONDS = 1.0
PORT_PROBE_SECONDS = 3.0
PROBE_TIMEOUT_SECONDS = 10.0      # /v1/models, /metrics, token counting


class ModelClient(abc.ABC):
    """What Manifold can ask of one instance's model servers. `port` is the
    loopback port the server listens on ON THE INSTANCE.

    Only the three original calls are abstract; the rest answer "this
    client cannot do that" by default, so a scripted test brain or a
    client for a simpler backend stays a few lines long.
    """

    @abc.abstractmethod
    async def model_info(self, port: int) -> dict:
        """GET /v1/models on the served endpoint (also a liveness probe)."""

    @abc.abstractmethod
    def chat_stream(self, port: int, payload: dict) -> AsyncIterator[str]:
        """POST /v1/chat/completions with stream=true; yields whole SSE
        events (each ending in a blank line) as the server sent them."""

    @abc.abstractmethod
    async def chat_completion(self, port: int, payload: dict) -> dict:
        """POST /v1/chat/completions with stream=false; returns the full
        OpenAI response object (choices + usage) verbatim."""

    async def list_models(self, port: int) -> dict:
        """GET /v1/models: every id the server answers to, base models and
        LoRA adapters alike."""
        return await self.model_info(port)

    def _unsupported(self, what: str) -> ModelClientError:
        return ModelClientError(
            f"{type(self).__name__} does not support {what}", status=501)

    async def embeddings(self, port: int, payload: dict) -> dict:
        """POST /v1/embeddings; the server's response verbatim."""
        raise self._unsupported("embeddings")

    async def tokenize(self, port: int, payload: dict) -> dict:
        """Count the prompt tokens of a chat request (model, messages,
        tools) with the server's own tokenizer and chat template. Returns
        {"count": int, "source": <the endpoint that answered>}; raises when
        the server has no way to count."""
        raise self._unsupported("token counting")

    async def metrics_text(self, port: int) -> str:
        """GET /metrics: the server's Prometheus page, as text."""
        raise self._unsupported("a metrics page")

    async def load_lora_adapter(self, port: int, name: str, path: str, *,
                                engine: str = "vllm") -> dict:
        """Load the adapter at `path` (a path ON THE INSTANCE) under `name`."""
        raise self._unsupported("loading LoRA adapters")

    async def unload_lora_adapter(self, port: int, name: str, *,
                                  engine: str = "vllm") -> dict:
        raise self._unsupported("unloading LoRA adapters")


def _json_or_none(resp):
    from app.safe_json import safe_json_loads

    try:
        raw = getattr(resp, "text", None)
        if isinstance(raw, str):
            return safe_json_loads(raw)
        return resp.json()
    except (ValueError, RecursionError):
        # RecursionError: nested too deep to parse; the same "not JSON"
        # answer, never an internal error (Phase 119 review round 4).
        return None


class RealModelClient(ModelClient):
    """Reaches the served model through the managed connection's pooled
    SSH tunnels (connections.TunnelPool): one forward and one HTTP client
    per (instance, port), opened on first use and closed when the SSH
    session they ride on ends."""

    def __init__(self, managed_connection):
        self._mc = managed_connection

    def _pool(self) -> TunnelPool:
        pool = getattr(self._mc, "tunnels", None)
        if pool is None:
            # A bare connection double (tests) without a pool of its own.
            pool = TunnelPool(self._mc)
            self._mc.tunnels = pool
        return pool

    async def _http(self, port: int) -> httpx.AsyncClient:
        try:
            return await self._pool().client(port)
        except TunnelUnavailable as exc:
            raise ModelClientError(str(exc), unreachable=True) from exc

    async def _port_refuses(self, port: int) -> bool:
        """Whether the instance refuses a connection to this port RIGHT NOW
        (the model server is not listening). Asked directly over SSH,
        because through a port forward a refused port and a server that
        died mid-request look the same: the local end of the tunnel always
        accepts, and then just closes."""
        session = self._mc.ssh_connection()
        opener = getattr(session, "open_connection", None)
        if opener is None:
            return False
        try:
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow a
            # cancel that arrives just after the call finished (review round 25).
            async with asyncio.timeout(PORT_PROBE_SECONDS):
                _, writer = await opener("127.0.0.1", port)
        except (asyncssh.ChannelOpenError, ConnectionRefusedError):
            return True
        except Exception:
            return False            # could not tell: not "refused"
        try:
            writer.close()
        except Exception:
            pass
        return False

    async def _failure(self, what: str, exc: httpx.HTTPError, port: int,
                       started: float) -> ModelClientError:
        """An httpx failure as a ModelClientError, deciding `unreachable`.

        Provably never sent: the connect itself failed. Also never
        processed: the connection closed at once (inside FAST_FAIL_SECONDS)
        AND the instance refuses the port, which is a server that was
        already down when the request arrived. A request that ran for a
        while before the connection died may have been what killed the
        server, and is not replayable.
        """
        unreachable = never_reached(exc)
        if not unreachable and isinstance(
                exc, (httpx.RemoteProtocolError, httpx.ReadError,
                      httpx.WriteError)):
            elapsed = asyncio.get_running_loop().time() - started
            if elapsed < FAST_FAIL_SECONDS:
                unreachable = await self._port_refuses(port)
        return ModelClientError(
            f"{what}: {type(exc).__name__}: {exc}".rstrip(": "),
            unreachable=unreachable)

    @staticmethod
    def _unencodable(exc: Exception) -> ModelClientError:
        """The request body cannot be written as JSON (a lone surrogate
        from a string cut mid-character, NaN). Nothing was sent, and the
        same request can never succeed: the client's to fix, so it reads
        as a 400 and nobody retries it."""
        return ModelClientError(
            f"the request could not be encoded as JSON: {exc}", status=400,
            body=json.dumps({"error": {
                "message": f"the request could not be encoded as JSON: "
                           f"{exc}"}}))

    async def _request(self, port: int, method: str, path: str, *,
                       what: str, json_body=None, headers=None,
                       timeout: float | None = None) -> httpx.Response:
        http = await self._http(port)
        kwargs: dict = {}
        if json_body is not None:
            kwargs["json"] = json_body
        if headers:
            kwargs["headers"] = headers
        if timeout is not None:
            kwargs["timeout"] = timeout
        started = asyncio.get_running_loop().time()
        try:
            return await http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise await self._failure(what, exc, port, started) from exc
        except (UnicodeEncodeError, ValueError, TypeError) as exc:
            raise self._unencodable(exc) from exc

    @staticmethod
    def _refused(resp: httpx.Response, text: str | None = None
                 ) -> ModelClientError:
        body = resp.text if text is None else text
        return ModelClientError(
            f"model returned {resp.status_code}: {body[:300]}",
            status=resp.status_code, body=body)

    async def model_info(self, port: int) -> dict:
        resp = await self._request(port, "GET", "/v1/models",
                                   what="model endpoint not responding",
                                   timeout=PROBE_TIMEOUT_SECONDS)
        if resp.status_code >= 400:
            raise ModelClientError(
                f"model endpoint not responding: /v1/models answered "
                f"{resp.status_code}", status=resp.status_code,
                body=resp.text)
        body = _json_or_none(resp)
        if not isinstance(body, dict):
            raise ModelClientError(
                "model endpoint not responding: /v1/models did not answer "
                "with a JSON object", status=resp.status_code, body=resp.text)
        return body

    async def chat_stream(self, port: int, payload: dict) -> AsyncIterator[str]:
        http = await self._http(port)
        started = asyncio.get_running_loop().time()
        answered = False
        try:
            async with http.stream(
                "POST", "/v1/chat/completions",
                json={**payload, "stream": True},
            ) as resp:
                answered = True
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise self._refused(resp, body)
                async for event in answer_events(resp):
                    yield event
        except httpx.HTTPError as exc:
            if answered:
                # The server had started answering: whatever happened, the
                # request ran.
                raise ModelClientError(
                    f"chat stream failed: {type(exc).__name__}: {exc}"
                    .rstrip(": ")) from exc
            raise await self._failure("chat stream failed", exc, port,
                                      started) from exc
        except (UnicodeEncodeError, ValueError, TypeError) as exc:
            if answered:
                raise
            raise self._unencodable(exc) from exc

    async def chat_completion(self, port: int, payload: dict) -> dict:
        resp = await self._request(port, "POST", "/v1/chat/completions",
                                   what="chat completion failed",
                                   json_body={**payload, "stream": False})
        if resp.status_code >= 400:
            raise self._refused(resp)
        body = _json_or_none(resp)
        if not isinstance(body, dict):
            raise ModelClientError(
                "chat completion failed: the model server did not answer "
                "with a JSON object", status=resp.status_code, body=resp.text)
        refuse_half(body)
        return body

    async def embeddings(self, port: int, payload: dict) -> dict:
        resp = await self._request(port, "POST", "/v1/embeddings",
                                   what="embeddings request failed",
                                   json_body=payload)
        if resp.status_code >= 400:
            raise self._refused(resp)
        body = _json_or_none(resp)
        if not isinstance(body, dict):
            raise ModelClientError(
                "embeddings request failed: the model server did not answer "
                "with a JSON object", status=resp.status_code, body=resp.text)
        return body

    async def tokenize(self, port: int, payload: dict) -> dict:
        """Ask the server to count, trying each engine's way in turn:

            POST /tokenize                              vLLM, SGLang
            POST /v1/chat/completions/input_tokens      llama.cpp

        A reply only counts when it carries an integer count. llama.cpp
        answers /tokenize with 200 and an EMPTY token list when given
        messages (it wants raw text there), and that is not a count of
        zero, so the list is never measured here.
        """
        chat = {k: payload[k] for k in ("model", "messages", "tools")
                if payload.get(k) is not None}
        attempts = (
            ("/tokenize", {**chat, "add_generation_prompt": True}, "count"),
            ("/v1/chat/completions/input_tokens", chat, "input_tokens"),
        )
        refusal: ModelClientError | None = None
        for path, body, key in attempts:
            resp = await self._request(port, "POST", path,
                                       what="token counting failed",
                                       json_body=body,
                                       timeout=PROBE_TIMEOUT_SECONDS)
            if resp.status_code >= 400:
                if resp.status_code not in (404, 405, 501) and refusal is None:
                    refusal = self._refused(resp)
                continue
            data = _json_or_none(resp)
            count = data.get(key) if isinstance(data, dict) else None
            if isinstance(count, int) and not isinstance(count, bool) \
                    and count >= 0:
                return {"count": count, "source": path}
        if refusal is not None:
            raise refusal
        raise ModelClientError(
            "this model server has no token-counting endpoint", status=501)

    async def metrics_text(self, port: int) -> str:
        resp = await self._request(port, "GET", "/metrics",
                                   what="metrics page not readable",
                                   timeout=PROBE_TIMEOUT_SECONDS)
        if resp.status_code >= 400:
            raise ModelClientError(
                f"metrics page not readable: /metrics answered "
                f"{resp.status_code}", status=resp.status_code,
                body=resp.text)
        return resp.text

    async def _lora(self, port: int, action: str, name: str, body: dict,
                    engine: str) -> dict:
        what = f"LoRA {action} failed"
        if engine == "vllm":
            path = body.get("lora_path", "")
            if path:
                body = {**body, "lora_path": path_for_this_load(
                    path, time.time_ns() // 1_000_000)}
            # 200 with a PLAIN-TEXT body on success; JSON errors otherwise.
            resp = await self._request(
                port, "POST", f"/v1/{action}_lora_adapter", what=what,
                json_body=body, timeout=LORA_TIMEOUT_SECONDS)
            said = resp.text.replace(body["lora_path"], path) if path \
                else resp.text
            if resp.status_code >= 400:
                raise self._refused(resp, said)
            return {"engine": engine, "lora_name": name,
                    "detail": said.strip()[:300] or None}
        if engine == "sglang":
            resp = await self._request(
                port, "POST", f"/{action}_lora_adapter", what=what,
                json_body=body, timeout=LORA_TIMEOUT_SECONDS,
                headers={"Authorization": f"Bearer {SGLANG_ADMIN_KEY}"})
            data = _json_or_none(resp)
            ok = isinstance(data, dict) and data.get("success") is True
            if resp.status_code >= 400 or not ok:
                # SGLang answers 400 with success=false; a 200 that does
                # not say success is not one either.
                raise ModelClientError(
                    f"model returned {resp.status_code}: {resp.text[:300]}",
                    status=resp.status_code if resp.status_code >= 400
                    else 502, body=resp.text)
            adapters = data.get("loaded_adapters")
            return {"engine": engine, "lora_name": name,
                    "loaded_adapters": adapters
                    if isinstance(adapters, dict) else None}
        raise ModelClientError(
            f"engine {engine!r} cannot {action} LoRA adapters at runtime "
            f"(supported: {', '.join(LORA_ENGINES)})", status=409)

    async def load_lora_adapter(self, port: int, name: str, path: str, *,
                                engine: str = "vllm") -> dict:
        return await self._lora(port, "load", name,
                                {"lora_name": name, "lora_path": path},
                                engine)

    async def unload_lora_adapter(self, port: int, name: str, *,
                                  engine: str = "vllm") -> dict:
        return await self._lora(port, "unload", name, {"lora_name": name},
                                engine)


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict)
                        and isinstance(p.get("text"), str))
    return ""


def _words(text: str) -> int:
    return len(text.split())


# Which instance a scoped mock view is answering for, during one call.
_MOCK_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "manifold_mock_scope", default=None)


class MockModelClient(ModelClient):
    """A canned OpenAI-compatible model server for tests and mock mode.

    It behaves like a server, not like a stub: /v1/models lists what is
    "served" (and any LoRA adapter loaded since), streams end with a
    finish chunk and honour stream_options.include_usage, and usage counts
    are counted, never a zero that means "not counted". A prompt (chat
    usage and /tokenize) is counted the way the harness and the gateway
    estimate one (estimate_tokens: bytes / 3.5 plus framing, which a real
    tokenizer is close to), so a check that compares the two compares like
    with like (review round 15/16). Completions and embedding inputs are
    counted in words.

    Default behaviour, in order:
      1. queue_error(...)  - the next request fails like an upstream error
      2. queue_reply(...)  - the next request gets exactly this reply
      3. a request with tools is answered per `tool_behavior`
      4. an Autopilot conversation (recognised by its system prompt) plays
         a small scripted agent, so the loop demos with zero spend
      5. a request for a training config gets an example of one
         (distill.demo_answer)
      6. anything else gets "Mock reply to: <last message>"
    """

    AUTOPILOT_SCRIPT = [
        '{"thought": "First see what GPUs exist and what they cost.",'
        ' "action": "list_instance_types", "args": {}}',
        '{"thought": "Now check what is currently running.",'
        ' "action": "list_instances", "args": {}}',
        '{"thought": "I have surveyed the account; reporting back.",'
        ' "action": "done", "args": {"summary": "Demo run complete: '
        'inspected the GPU catalog and the running instances. In a real '
        'run I would launch, run jobs, and terminate based on your goal."}}',
    ]

    # How the mock answers a request that offers tools (Phase 115's agent
    # probe, or any tool-using client): "call" returns a parsed tool call,
    # "text" answers in prose, "inline" leaves the call in the text (a
    # server whose tool parser did not match), "think" spends the budget
    # reasoning inline, "error" fails, "hang" never answers.
    TOOL_BEHAVIORS = ("call", "text", "inline", "think", "error", "hang")

    DEFAULT_MODEL = "mock/llama-3-8b"

    def __init__(self, model_id: str | None = None, *,
                 tool_behavior: str = "call",
                 max_model_len: int | None = None):
        if tool_behavior not in self.TOOL_BEHAVIORS:
            raise ValueError(f"tool_behavior must be one of "
                             f"{self.TOOL_BEHAVIORS}")
        self._explicit_model = model_id is not None
        self.model_id = model_id or self.DEFAULT_MODEL
        self.tool_behavior = tool_behavior
        self.max_model_len = max_model_len
        self._registry: Callable[[int], list[str]] | None = None
        self.requests: list[dict] = []
        # Tool-bearing requests are kept apart so a background agent probe
        # never shifts what a test reads from `requests`.
        self.tool_requests: list[dict] = []
        self.embedding_requests: list[dict] = []
        self.tokenize_requests: list[dict] = []
        self.lora_calls: list[dict] = []
        # (scope, port) -> name -> path. scope is "" for direct use and the
        # instance for a scoped view (see scoped()).
        self.loras: dict[tuple[str, int], dict[str, str]] = {}
        self._replies: list[dict] = []
        self._errors: list[ModelClientError] = []
        # Knobs a test turns to make this server a different server.
        self.lora_supported = True
        self.tokenize_supported = True
        self.embeddings_supported = True
        self.metrics_error: ModelClientError | None = None
        self.load = {"running": 0.0, "waiting": 0.0, "kv_usage": 0.0}

    # -- what is served ------------------------------------------------------

    def bind_registry(self, lookup: Callable[[int], list[str]]) -> None:
        """Let /v1/models mirror what the app says is served on a port
        (the serving registry's model ids), the way a real server answers
        to the name it was started with. A model_id passed to the
        constructor still wins."""
        self._registry = lookup

    def scoped(self, scope: Callable[[], str],
               lookup: Callable[[str, int], list[str]]) -> "ModelClient":
        """This mock as ONE instance's model server.

        The app shares a single mock across every instance, and a mock
        that answered identically everywhere would make two instances
        serving different models look like replicas of both. A scoped view
        lists only what its own instance serves and keeps its own loaded
        adapters; everything else (scripted replies, recorded requests,
        the knobs) is the shared mock's, so a test still drives and
        inspects one object.
        """
        return _ScopedMock(self, scope, lookup)

    def _view(self) -> tuple[str, Callable | None]:
        """(scope, registry lookup) for the call in progress: a scoped
        view's while it is calling in, else this mock's own."""
        view = _MOCK_SCOPE.get()
        return view if view is not None else ("", self._registry)

    def base_ids(self, port: int) -> list[str]:
        _, lookup = self._view()
        if not self._explicit_model and lookup is not None:
            try:
                ids = [i for i in lookup(port) if i]
            except Exception:
                ids = []
            if ids:
                return ids
        return [self.model_id]

    def served_ids(self, port: int) -> list[str]:
        scope, _ = self._view()
        return self.base_ids(port) + list(self.loras.get((scope, port), {}))

    async def model_info(self, port: int) -> dict:
        scope, _ = self._view()
        data = []
        bases = self.base_ids(port)
        for base in bases:
            entry = {"id": base, "object": "model"}
            if self.max_model_len is not None:
                entry["max_model_len"] = self.max_model_len
            data.append(entry)
        for name, path in self.loras.get((scope, port), {}).items():
            data.append({"id": name, "object": "model", "root": path,
                         "parent": bases[0], "max_model_len": None})
        return {"object": "list", "data": data}

    # -- scripting -------------------------------------------------------------

    def queue_reply(self, *, content: str | None = None,
                    reasoning: str | None = None,
                    tool_calls: list[dict] | None = None,
                    finish_reason: str | None = None,
                    usage: dict | None = None,
                    stop_reason: str | None = None) -> None:
        """The next chat request (streamed or not) gets exactly this.
        tool_calls: [{"name": ..., "arguments": <str or dict>, "id"?: ...}].
        usage: the usage object to report, verbatim; default is counted."""
        self._replies.append({
            "content": content, "reasoning": reasoning,
            "tool_calls": tool_calls or [], "finish_reason": finish_reason,
            "usage": usage, "stop_reason": stop_reason})

    def queue_error(self, message: str, *, status: int | None = None,
                    body: str | None = None,
                    unreachable: bool = False) -> None:
        """The next chat request fails the way an upstream failure does."""
        self._errors.append(ModelClientError(
            message, status=status, body=body, unreachable=unreachable))

    # -- chat ----------------------------------------------------------------

    def _record(self, port: int, payload: dict) -> None:
        bucket = self.tool_requests if payload.get("tools") else self.requests
        bucket.append({"port": port, "payload": payload})

    async def _reply_for(self, payload: dict, *, stream: bool) -> dict:
        if self._errors:
            raise self._errors.pop(0)
        if self._replies:
            return self._replies.pop(0)
        messages = payload.get("messages") or []
        if payload.get("tools"):
            last = messages[-1] if messages else {}
            if isinstance(last, dict) and last.get("role") == "tool":
                # The client ran the tool and sent its result: a model
                # answers that, it does not make the same call again (an
                # agent pointed at mock mode would never finish a turn).
                # A session adds its own remarks to the model at the end.
                result = _message_text(last.get("content")).split(
                    "\n\n<harness_status>")[0]
                return {"content": "Mock mode: no model is running, so this "
                                   "answer is not one. The tool returned:"
                                   f"\n\n{result}", "reasoning": None,
                        "tool_calls": [], "finish_reason": None,
                        "usage": None, "stop_reason": None}
            return await self._tool_reply_spec(payload)
        system = _message_text(messages[0].get("content")) if messages else ""
        if stream and system.startswith("You are Manifold Autopilot"):
            turn = sum(1 for m in messages if m.get("role") == "assistant")
            idx = min(turn, len(self.AUTOPILOT_SCRIPT) - 1)
            text = self.AUTOPILOT_SCRIPT[idx]
        else:
            last = _message_text(messages[-1].get("content")) \
                if messages else ""
            text = demo_answer(last) or f"Mock reply to: {last}"
        return {"content": text, "reasoning": None, "tool_calls": [],
                "finish_reason": None, "usage": None, "stop_reason": None}

    async def _tool_reply_spec(self, payload: dict) -> dict:
        behavior = self.tool_behavior
        if behavior == "error":
            raise ModelClientError("mock model: 500 Internal Server Error",
                                   status=500)
        if behavior == "hang":
            await asyncio.sleep(3600)
        tools = payload.get("tools") or []
        name = ((tools[0] or {}).get("function") or {}).get("name", "tool")
        arguments = {"timezone": "UTC"}
        for tool in tools:
            # A Workbench session: a call that works, not the first tool with
            # an argument it does not have.
            function = (tool or {}).get("function") or {}
            op = ((function.get("parameters") or {}).get("properties")
                  or {}).get("op") or {}
            if "list_instances" in (op.get("enum") or ()):
                name, arguments = function["name"], {"op": "list_instances"}
        spec = {"content": None, "reasoning": None, "tool_calls": [],
                "finish_reason": "stop", "usage": None, "stop_reason": None,
                "bare": True}
        if behavior == "call":
            spec["tool_calls"] = [{"id": "call_mock", "name": name,
                                   "arguments": arguments}]
            spec["finish_reason"] = "tool_calls"
        elif behavior == "text":
            spec["content"] = "It is noon UTC."
        elif behavior == "inline":
            spec["content"] = (f'<tool_call>{{"name": "{name}", '
                               f'"arguments": {{"timezone": "UTC"}}}}'
                               f'</tool_call>')
        else:   # think
            spec["content"] = "<think>The user wants the time. I should"
            spec["finish_reason"] = "length"
        return spec

    @staticmethod
    def _calls(spec: dict) -> list[dict]:
        out = []
        for i, call in enumerate(spec["tool_calls"]):
            arguments = call.get("arguments", {})
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            out.append({"id": call.get("id") or f"call_mock_{i}",
                        "type": "function",
                        "function": {"name": call["name"],
                                     "arguments": arguments}})
        return out

    def _usage(self, payload: dict, spec: dict) -> dict:
        if spec.get("usage") is not None:
            return spec["usage"]
        # Counted the way the harness and the gateway estimate a prompt
        # (bytes / 3.5 of the messages AND the tools, plus framing per
        # message), which a real tokenizer's count is close to. A word
        # count left out the tools and framing, always under half the
        # estimate, so the harness read every mock reply as a prompt the
        # server had cut (DESIGN 20.7, F12; review round 15, conf3).
        prompt = estimate_tokens(payload)
        completion = (_words(spec.get("content") or "")
                      + _words(spec.get("reasoning") or "")
                      + sum(_words(c["function"]["arguments"])
                            for c in self._calls(spec)))
        return {"prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion}

    def _finish(self, spec: dict) -> str:
        if spec.get("finish_reason"):
            return spec["finish_reason"]
        return "tool_calls" if spec["tool_calls"] else "stop"

    async def chat_stream(self, port: int, payload: dict) -> AsyncIterator[str]:
        self._record(port, payload)
        spec = await self._reply_for(payload, stream=True)
        model = payload.get("model") or self.model_id

        def chunk(delta: dict | None, finish: str | None = None, **extra):
            body = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [] if delta is None else [{
                        "index": 0, "delta": delta, "finish_reason": finish}]}
            if finish and spec.get("stop_reason") and body["choices"]:
                body["choices"][0]["stop_reason"] = spec["stop_reason"]
            body.update(extra)
            return f"data: {json.dumps(body)}\n\n"

        for key, text in (("reasoning_content", spec.get("reasoning")),
                          ("content", spec.get("content"))):
            if not text:
                continue
            for i, word in enumerate(text.split(" ")):
                yield chunk({key: ("" if i == 0 else " ") + word})
                await asyncio.sleep(0)   # yield control, like a real stream
        for i, call in enumerate(self._calls(spec)):
            arguments = call["function"]["arguments"]
            half = len(arguments) // 2
            yield chunk({"tool_calls": [{
                "index": i, "id": call["id"], "type": "function",
                "function": {"name": call["function"]["name"],
                             "arguments": ""}}]})
            for piece in (arguments[:half], arguments[half:]):
                if piece:
                    yield chunk({"tool_calls": [{
                        "index": i, "function": {"arguments": piece}}]})
            await asyncio.sleep(0)
        yield chunk({}, self._finish(spec))
        if (payload.get("stream_options") or {}).get("include_usage"):
            yield chunk(None, usage=self._usage(payload, spec))
        yield "data: [DONE]\n\n"

    async def chat_completion(self, port: int, payload: dict) -> dict:
        self._record(port, payload)
        spec = await self._reply_for(payload, stream=False)
        message: dict = {"role": "assistant", "content": spec.get("content")}
        if spec.get("reasoning"):
            message["reasoning_content"] = spec["reasoning"]
        calls = self._calls(spec)
        if calls:
            message["tool_calls"] = calls
        choice = {"index": 0, "message": message,
                  "finish_reason": self._finish(spec)}
        if spec.get("stop_reason"):
            choice["stop_reason"] = spec["stop_reason"]
        body = {"id": "chatcmpl-mock", "object": "chat.completion",
                "created": 0, "model": payload.get("model") or self.model_id,
                "choices": [choice]}
        if not spec.get("bare"):
            body["usage"] = self._usage(payload, spec)
        return body

    # -- the rest of the server ---------------------------------------------

    async def embeddings(self, port: int, payload: dict) -> dict:
        self.embedding_requests.append({"port": port, "payload": payload})
        if not self.embeddings_supported:
            raise ModelClientError(
                'model returned 404: {"detail":"Not Found"}', status=404,
                body='{"detail":"Not Found"}')
        raw = payload.get("input")
        inputs = [raw] if isinstance(raw, str) else list(raw or [])
        data = []
        for i, text in enumerate(inputs):
            digest = hashlib.sha256(str(text).encode()).digest()
            data.append({"object": "embedding", "index": i,
                         "embedding": [round(b / 255.0 - 0.5, 6)
                                       for b in digest[:8]]})
        tokens = sum(_words(str(t)) for t in inputs)
        return {"object": "list", "data": data,
                "model": payload.get("model") or self.model_id,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    async def tokenize(self, port: int, payload: dict) -> dict:
        self.tokenize_requests.append({"port": port, "payload": payload})
        if not self.tokenize_supported:
            raise ModelClientError(
                "this model server has no token-counting endpoint",
                status=501)
        # The same count chat usage reports for this prompt (see the class
        # docstring), so /tokenize and usage never disagree.
        return {"count": estimate_tokens(payload), "source": "/tokenize"}

    async def metrics_text(self, port: int) -> str:
        if self.metrics_error is not None:
            raise self.metrics_error
        name = self.base_ids(port)[0]
        return (
            f'vllm:num_requests_running{{engine="0",model_name="{name}"}} '
            f'{float(self.load["running"])}\n'
            f'vllm:num_requests_waiting{{engine="0",model_name="{name}"}} '
            f'{float(self.load["waiting"])}\n'
            f'vllm:kv_cache_usage_perc{{engine="0",model_name="{name}"}} '
            f'{float(self.load["kv_usage"])}\n')

    async def load_lora_adapter(self, port: int, name: str, path: str, *,
                                engine: str = "vllm") -> dict:
        scope, _ = self._view()
        self.lora_calls.append({"action": "load", "port": port, "name": name,
                                "path": path, "engine": engine})
        if not self.lora_supported or engine not in LORA_ENGINES:
            raise ModelClientError(
                'model returned 404: {"detail":"Not Found"}', status=404,
                body='{"detail":"Not Found"}')
        loaded = self.loras.setdefault((scope, port), {})
        if name in loaded:
            body = json.dumps({"error": {
                "message": f"The lora adapter '{name}' has already been "
                           f"loaded.", "type": "InvalidUserInput",
                "param": None, "code": 400}})
            raise ModelClientError(f"model returned 400: {body}", status=400,
                                   body=body)
        loaded[name] = path
        return {"engine": engine, "lora_name": name,
                "detail": f"Success: LoRA adapter '{name}' added "
                          f"successfully."}

    async def unload_lora_adapter(self, port: int, name: str, *,
                                  engine: str = "vllm") -> dict:
        scope, _ = self._view()
        self.lora_calls.append({"action": "unload", "port": port,
                                "name": name, "engine": engine})
        loaded = self.loras.get((scope, port), {})
        if name not in loaded:
            body = json.dumps({"error": {
                "message": f"The lora adapter '{name}' cannot be found.",
                "type": "NotFoundError", "param": None, "code": 404}})
            raise ModelClientError(f"model returned 404: {body}", status=404,
                                   body=body)
        del loaded[name]
        return {"engine": engine, "lora_name": name,
                "detail": f"Success: LoRA adapter '{name}' removed "
                          f"successfully."}


class _ScopedMock(ModelClient):
    """MockModelClient.scoped(): the shared mock, seen as one instance.

    The view sets a context variable around each call that depends on the
    instance, and the mock's own (public, overridable) methods read it. So
    a test's MockModelClient subclass keeps working unchanged: its
    overrides are still what gets called.
    """

    def __init__(self, parent: MockModelClient, scope: Callable[[], str],
                 lookup: Callable[[str, int], list[str]]):
        self._parent = parent
        self._scope = scope
        self._lookup = lookup

    def __getattr__(self, name: str):
        # Scripting and inspection (queue_reply, requests, the knobs) are
        # the shared mock's.
        return getattr(self._parent, name)

    def _enter(self):
        scope = self._scope()
        return _MOCK_SCOPE.set(
            (scope, lambda port: self._lookup(scope, port)))

    async def model_info(self, port: int) -> dict:
        token = self._enter()
        try:
            return await self._parent.model_info(port)
        finally:
            _MOCK_SCOPE.reset(token)

    def served_ids(self, port: int) -> list[str]:
        token = self._enter()
        try:
            return self._parent.served_ids(port)
        finally:
            _MOCK_SCOPE.reset(token)

    def chat_stream(self, port: int, payload: dict) -> AsyncIterator[str]:
        return self._parent.chat_stream(port, payload)

    async def chat_completion(self, port: int, payload: dict) -> dict:
        return await self._parent.chat_completion(port, payload)

    async def embeddings(self, port: int, payload: dict) -> dict:
        return await self._parent.embeddings(port, payload)

    async def tokenize(self, port: int, payload: dict) -> dict:
        return await self._parent.tokenize(port, payload)

    async def metrics_text(self, port: int) -> str:
        token = self._enter()
        try:
            return await self._parent.metrics_text(port)
        finally:
            _MOCK_SCOPE.reset(token)

    async def load_lora_adapter(self, port: int, name: str, path: str, *,
                                engine: str = "vllm") -> dict:
        token = self._enter()
        try:
            return await self._parent.load_lora_adapter(
                port, name, path, engine=engine)
        finally:
            _MOCK_SCOPE.reset(token)

    async def unload_lora_adapter(self, port: int, name: str, *,
                                  engine: str = "vllm") -> dict:
        token = self._enter()
        try:
            return await self._parent.unload_lora_adapter(
                port, name, engine=engine)
        finally:
            _MOCK_SCOPE.reset(token)
