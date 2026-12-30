"""The /v1 gateway's HTTP routes (Phase 116).

Manifold's model servers speak OpenAI chat completions. Clients speak
three protocols, and this module is where each one meets the gateway:

    POST /v1/chat/completions        OpenAI Chat        (anything OpenAI-shaped)
    POST /v1/messages                Anthropic Messages (Claude Code, SDKs)
    POST /v1/messages/count_tokens
    POST /v1/responses               OpenAI Responses   (Codex CLI, Agents SDK)
    POST /v1/embeddings
    GET  /v1/models

Every route is the same five steps, and none of them holds a rule of its
own: the rules live in the modules they call.

    1. authenticate            the proxy key or a principal token
    2. translate the request   gateway_anthropic / gateway_responses (pure)
    3. route it                gateway_router.Gateway.plan
    4. run it                  Gateway.chat_completion / chat_stream, then
                               gateway_middleware (think split, tool repair)
    5. translate the reply     the protocol's encoder, and one telemetry row

These routes live here rather than in main.py (which holds every other
route) because they share a streaming pipeline main.py has no other use
for; DECISIONS.md has the entry. main.py only calls
register_gateway_routes().

/v1/ is exempt from the token middleware (auth.EXEMPT_PREFIXES), so each
route authenticates itself: OpenAI and Anthropic clients send their key in
different headers and expect their own error envelope, which a shared
middleware cannot give them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import AsyncIterator, Callable

import anyio
from fastapi import Request
from fastapi.responses import StreamingResponse

from .auth import role_allows, token_matches
from .gateway_anthropic import (
    AnthropicRequestError,
    AnthropicStreamEncoder,
    UnparseableToolCall,
    context_overflow_message,
    error_body as anthropic_error_body,
    message_from_canonical,
    to_openai as anthropic_to_openai,
)
from .gateway_balance import affinity_key
from .gateway_middleware import (
    ChatStreamNormalizer,
    Finish,
    MiddlewareOptions,
    OpenAIStreamEncoder,
    StreamError,
    ToolCallEvent,
    UpstreamShapeError,
    Usage,
    apply_to_completion,
    chat_message_from_canonical,
    estimate_tokens,
    normalize_completion,
    sse_data,
)
from .gateway_responses import (
    ResponsesRequestError,
    ResponsesStreamEncoder,
    response_from_canonical,
    to_openai as responses_to_openai,
)
from .gateway_router import Gateway, RequestLog, RouteError
from .guides import guide
# Every /v1 answer is written by the writer that cannot fail: a model
# server's reply can hold NaN or Infinity (some emit them in logprobs or
# embeddings), which strict JSON cannot carry; that value is left out
# rather than the whole answer becoming a 500 (Phase 119 review round 5).
from .safe_json import SafeJSONResponse

logger = logging.getLogger("manifold.gateway")

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
# An SSE comment: every client's parser skips it, none mistakes it for data.
KEEPALIVE_COMMENT = ": keep-alive\n\n"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


# ---------------------------------------------------------------------------
# authentication
# ---------------------------------------------------------------------------


def presented_token(request: Request) -> str:
    """The credential the client sent. OpenAI clients (and the current
    Anthropic SDKs) send `Authorization: Bearer`; older Anthropic SDKs and
    Claude Code with ANTHROPIC_API_KEY send `x-api-key`. Both are read on
    every route."""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
        if token:
            return token
    return request.headers.get("x-api-key", "").strip()


def authenticate(request: Request, needed_role: str, *, settings,
                 principal_resolver, env_file,
                 token_enforced: bool = True) -> str:
    """The name of the caller, for attribution. Raises RouteError (401 /
    403) when the request may not proceed.

    The dedicated proxy key is THE credential when set (no principal, no
    role: it exists only to talk to models). Otherwise any valid API
    credential works, the .env token or a minted principal's, and the
    principal's role must clear the route's bar. Neither configured = open:
    the mock/test harness and an explicitly tokenless dev backend.
    Production always holds an api_token after first boot, so a real
    backend is fail-closed here.

    token_enforced is False where the rest of the API does not enforce the
    API token either (mock mode: the token outlives a real-mode start, and
    a demo that asks for a credential on /v1 while every other route is
    open helps nobody). A proxy key, set on purpose, is always enforced.
    """
    api_token = settings.api_token if token_enforced else ""
    if not settings.proxy_api_key and not api_token:
        return "anonymous"
    if not api_token:
        principal_resolver = None
    token = presented_token(request)
    if settings.proxy_api_key and token \
            and token_matches(token, settings.proxy_api_key):
        return "proxy_key"
    identity = (principal_resolver.resolve(token)
                if token and principal_resolver is not None else None)
    if identity is None:
        # Points at where the credential lives, never its value.
        raise RouteError(
            401, "Invalid API key. Use MANIFOLD_PROXY_KEY (or, if that is "
                 f"unset, MANIFOLD_API_TOKEN) from Manifold's .env "
                 f"({env_file}); see {guide('openai-proxy')}",
            "invalid_api_key", "authentication_error")
    name, role = identity
    if not role_allows(role, needed_role):
        raise RouteError(
            403, f"'{name}' has role '{role}', but this endpoint needs "
                 f"'{needed_role}'. An admin can mint a token with the "
                 f"right role on the Settings page.",
            "insufficient_role", "permission_error")
    return name


# ---------------------------------------------------------------------------
# error envelopes
# ---------------------------------------------------------------------------


def _error_headers(err: RouteError, request_id: str) -> dict:
    headers = {"x-request-id": request_id}
    if err.retry_after is not None:
        headers["retry-after"] = str(int(err.retry_after))
    return headers


def openai_error(err: RouteError, request_id: str) -> SafeJSONResponse:
    return SafeJSONResponse(
        status_code=err.status,
        content={"error": {**(err.extra or {}), "message": err.message,
                           "type": err.kind, "code": err.code}},
        headers=_error_headers(err, request_id))


_ANTHROPIC_KINDS = {
    "authentication_error": "authentication_error",
    "permission_error": "permission_error",
    "rate_limit_error": "rate_limit_error",
}


def anthropic_message(err: RouteError) -> str:
    """The error text an Anthropic client should read. A context overflow
    is reworded to the sentence Claude Code looks for ("prompt is too
    long"), which is what makes it compact the conversation and carry on
    instead of failing the turn."""
    if err.code == "context_length_exceeded":
        return context_overflow_message(err.message) or err.message
    return err.message


def anthropic_error(err: RouteError, request_id: str) -> SafeJSONResponse:
    # Claude Code has a text of its own for a 404: "There's an issue with the
    # selected model". Ours, which names the models that are there, it shows
    # only with a 400 (Phase 356).
    status = 400 if err.code in ("model_not_found", "no_model_served") \
        and err.status == 404 else err.status
    body = anthropic_error_body(
        status, anthropic_message(err),
        _ANTHROPIC_KINDS.get(err.kind), request_id=request_id)
    if err.extra:
        # Same structured fields as the OpenAI envelope, inside `error`.
        body["error"] = {**err.extra, **body["error"]}
    return SafeJSONResponse(
        status_code=status,
        content=body,
        headers={**_error_headers(err, request_id),
                 "request-id": request_id})


# ---------------------------------------------------------------------------
# streaming plumbing
# ---------------------------------------------------------------------------


async def _pull(stream) -> tuple[bool, str | None]:
    """One event from an async generator as (True, event), or (False, None)
    at its end. (A task cannot carry StopAsyncIteration, hence the pair.)"""
    try:
        return True, await stream.__anext__()
    except StopAsyncIteration:
        return False, None


# How long a streaming route waits for the upstream's first event before
# it starts the response anyway. A refusal arrives in milliseconds; a first
# token can take much longer, and the response must not wait for it (nor
# look like a slow request to the diagnostics that hunt for a frozen
# backend).
PRIME_SECONDS = 2.0


async def prime(stream, seconds: float = PRIME_SECONDS) -> asyncio.Task:
    """Start reading `stream` and wait up to `seconds` for its first event.

    A model server refuses a bad request (a prompt that does not fit, an
    unknown parameter) at once, before it streams anything, and that
    refusal should reach the client as a real HTTP error, not as an event
    inside a 200. But a slow first token must not hold the response
    headers back either: clients give up on a request that shows no sign
    of life. So: wait a moment. A failure inside that moment raises here
    (RouteError) and becomes an HTTP error; otherwise the returned task is
    handed to relay(), and whatever happens later is reported in-stream.
    """
    task = asyncio.ensure_future(_pull(stream))
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if done:
        task.result()              # raises the stream's own early failure
    return task


async def abandon(task: asyncio.Task | None, stream) -> None:
    """Stop reading an upstream stream nobody will consume: cancel the
    pending read and close the stream, so the model server stops
    generating for a client that left and the tunnel's connection goes
    back to the pool. Safe to call twice and after a normal end.

    Shielded: Starlette cancels a response whose client left again and again
    until it has ended. The second time hit httpx while it was closing the
    connection, which then stayed open: the model wrote on for nobody, and
    after 32 of those a local engine got no request any more (Phase 370)."""
    with anyio.CancelScope(shield=True):
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            try:
                await task
            except BaseException:
                pass
        try:
            await stream.aclose()
        except Exception:
            pass


async def while_there(request: Request, work):
    """What `work` returns, or the end of it when the client leaves first. An
    answer in one piece has nothing to notice that by: the model wrote it to
    the end, and a client that asks again after its own time limit made the
    next one slower (Phase 370). The request's body must have been read."""
    async def leaves() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    working, leaving = asyncio.ensure_future(work), asyncio.ensure_future(leaves())
    try:
        await asyncio.wait({working, leaving}, return_when=asyncio.FIRST_COMPLETED)
        if working.done():
            return working.result()
        raise RouteError(499, "client disconnected", "client_disconnected")
    finally:
        working.cancel()
        leaving.cancel()
        await asyncio.gather(working, leaving, return_exceptions=True)


async def relay(task: asyncio.Task, stream,
                seconds: float | None) -> AsyncIterator[str | None]:
    """The stream's events, starting with the primed `task`. Yields None
    whenever `seconds` pass with nothing from upstream, so the caller can
    send its protocol's keep-alive (seconds None: never). Always closes
    the upstream stream, including when the client goes away mid-reply."""
    pending: asyncio.Task | None = task
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(_pull(stream))
            done, _ = await asyncio.wait({pending}, timeout=seconds)
            if not done:
                yield None
                continue
            more, event = pending.result()
            pending = None
            if not more:
                return
            yield event
    finally:
        await abandon(pending, stream)


class ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse that always runs `on_close` when it is over,
    however it ends.

    Starlette stops iterating the body when the client disconnects, but
    nothing then closes the generator, and a generator that was never
    started (the client left before the first byte) has no `finally` to
    run at all. Its upstream stream would stay open, with the model still
    generating, until the garbage collector got to it. on_close is the
    route's own idempotent cleanup.
    """

    def __init__(self, content, *, on_close: Callable, **kwargs):
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            await self._on_close()


def _usage_from_body(body) -> Usage:
    return Usage.from_openai(body.get("usage") if isinstance(body, dict)
                             else None)


def _says_raw(request: Request) -> bool:
    return request.headers.get("x-manifold-raw", "").strip() == "1"


def _wants_raw(request: Request, body: dict) -> bool:
    """X-Manifold-Raw: 1 turns the reliability middleware off for one
    request. It is also off, without asking, for a request the middleware
    does not understand: several choices at once, or logprobs (rewriting
    the text would leave them describing tokens that are no longer there).
    """
    if _says_raw(request):
        return True
    n = body.get("n")
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return True
    return bool(body.get("logprobs"))


_HEADER_TOKEN = re.compile(r"[A-Za-z0-9_.:/-]{1,64}")


def header_list(names) -> str:
    """Client-supplied names (dropped tools) as a response header value.
    A header carries latin-1 without control characters, and these names
    come straight from the request, so anything that is not a plain token
    is reported as "unnamed" instead of breaking the response it rides
    on. At most 32 are listed."""
    safe = [name if isinstance(name, str) and _HEADER_TOKEN.fullmatch(name)
            else "unnamed" for name in list(names)[:32]]
    return ",".join(safe)


MIN_KEEPALIVE_SECONDS = 1.0


def keepalive_seconds(gateway: Gateway) -> float | None:
    """Seconds of silence toward the client before a keep-alive, or None
    when keep-alives are off (gateway.ping_seconds of 0 or less, this
    project's convention for "off"). Never shorter than a second: a tiny
    value would turn a thinking model into a flood of pings."""
    seconds = gateway.tunables.ping_seconds
    if seconds is None or seconds <= 0:
        return None
    return max(MIN_KEEPALIVE_SECONDS, float(seconds))


# What the request log says when a model server reported a failure inside
# its stream. The server's words went to the client; they are not kept (they
# can quote the request back).
UPSTREAM_STREAM_ERROR = (
    "the model server reported an error in its stream; its message was "
    "returned to the client and is not kept here", "upstream_stream_error")


def internal_error(request_id: str) -> RouteError:
    """What a client is told when the gateway itself failed: enough to
    quote in a bug report, nothing about the internals."""
    return RouteError(
        500, f"The gateway hit an internal error handling this request "
             f"({request_id}). It is in Manifold's log.",
        "internal_error", "api_error")


async def stream_reply(gateway: Gateway, log: RequestLog, first, upstream, *,
                       normalizer: ChatStreamNormalizer,
                       encode: Callable[[object], list[str]],
                       fail: Callable[[RouteError], list[str]],
                       ping: str, opening: list[str] = (),
                       encoder_error: Callable[[], str | None] = lambda: None,
                       on_finish: Callable[[list], None] | None = None,
                       request_id: str = "") -> AsyncIterator[str]:
    """One streamed reply, for any protocol: upstream events in, the
    protocol's own events out, and the telemetry row written exactly once.

    encode(canonical event) -> the protocol's SSE strings for it.
    fail(RouteError) -> the protocol's terminal error event(s).
    ping -> the protocol's keep-alive.

    Keep-alives go out whenever the CLIENT has been sent nothing for
    ping_seconds, whether the model is silent or busy. The second case
    matters: tool calls are held until they are complete, so a model
    writing a long one streams steadily to the gateway while the client
    sees nothing at all, and clients drop a connection that stays silent
    for a few minutes.
    """
    seconds = keepalive_seconds(gateway)
    clock = asyncio.get_running_loop().time
    last_sent = clock()
    seen: list = []
    try:
        for text in opening:
            yield text
        async for event in relay(first, upstream, seconds):
            if event is None:
                yield ping
                last_sent = clock()
                continue
            canonical = normalizer.feed_sse(event)
            if normalizer.first_token:
                gateway.mark_first_token(log)
            wrote = False
            for item in canonical:
                seen.append(item)
                if isinstance(item, StreamError):
                    log.error, log.error_code = UPSTREAM_STREAM_ERROR
                for text in encode(item):
                    wrote = True
                    yield text
            if wrote:
                last_sent = clock()
            elif seconds is not None and clock() - last_sent >= seconds:
                yield ping
                last_sent = clock()
        final = normalizer.finish()
        for item in final:
            seen.append(item)
            if isinstance(item, Finish):
                log.set_usage(item.usage)
                log.tool_calls_count = normalizer.tool_calls
                log.tool_repairs_count = normalizer.repairs
            elif isinstance(item, StreamError):
                log.error, log.error_code = UPSTREAM_STREAM_ERROR
            for text in encode(item):
                yield text
        refused = encoder_error()
        if log.error_code is None and refused:
            log.error, log.error_code = refused, "unusable_model_output"
        if on_finish is not None and log.error_code is None:
            on_finish(seen)
        gateway.finish_log(log, 200, error=log.error, code=log.error_code)
    except RouteError as err:
        # The upstream failed after the response had started.
        for text in fail(err):
            yield text
        gateway.finish_log(log, 200, failure=err)
    except (asyncio.CancelledError, GeneratorExit):
        gateway.finish_log(log, 200, error="client disconnected",
                           code="client_disconnected")
        raise
    except Exception as exc:
        logger.exception("gateway stream %s failed", request_id)
        for text in fail(internal_error(request_id)):
            yield text
        gateway.finish_log(
            log, 200, error=f"internal error: {type(exc).__name__}",
            code="internal_error")


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------


def register_gateway_routes(app, *, gateway: Gateway, settings,
                            principal_resolver, env_file,
                            token_enforced: bool = True) -> None:

    def auth(request: Request, role: str) -> str:
        return authenticate(request, role, settings=settings,
                            principal_resolver=principal_resolver,
                            env_file=env_file, token_enforced=token_enforced)

    def note_clamp(headers: dict, plan) -> dict:
        """Say so when max_tokens was cut to fit the model's context."""
        if plan.clamped_max_tokens is not None:
            headers["x-manifold-max-tokens"] = str(plan.clamped_max_tokens)
        return headers

    async def json_body(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:
            raise RouteError(400, "Request body is not valid JSON.",
                             "invalid_json")
        if not isinstance(body, dict):
            raise RouteError(400, "The request body must be a JSON object.",
                             "invalid_json")
        try:
            # A string cut in the middle of a character arrives as a lone
            # surrogate. JSON can carry it; UTF-8 cannot, so no model
            # server could be sent it and no reply could echo it back.
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            raise RouteError(
                400, "The request contains text that is not valid Unicode "
                     "(a lone surrogate, usually a string cut in the middle "
                     "of a character).", "invalid_unicode")
        except (ValueError, RecursionError):
            raise RouteError(400, "The request body could not be read as "
                                  "JSON data.", "invalid_json")
        return body

    ping_seconds = keepalive_seconds(gateway)

    def failed(log: RequestLog | None, err: RouteError) -> None:
        if log is not None:
            gateway.finish_log(log, err.status, failure=err)

    def model_name(body: dict) -> str:
        """The request's `model`. Absent is allowed (a single-model fleet
        answers anyway); anything that is not a string is a 400, not
        something to str() into the request log."""
        model = body.get("model")
        if model is None:
            return ""
        if not isinstance(model, str):
            raise RouteError(400, "`model` must be a string.",
                             "invalid_model")
        return model

    def crashed(log: RequestLog | None, request_id: str,
                exc: Exception) -> RouteError:
        """Anything that is not a RouteError is a bug in the gateway. The
        client still gets its protocol's envelope, and the request still
        gets its telemetry row."""
        logger.exception("gateway request %s failed", request_id)
        err = internal_error(request_id)
        if log is not None:
            gateway.finish_log(
                log, 500, error=f"internal error: {type(exc).__name__}",
                code="internal_error")
        return err

    def streaming(events, *, first, upstream, log, headers):
        async def on_close() -> None:
            await abandon(first, upstream)
            # A no-op when the stream already finished and logged itself.
            gateway.finish_log(log, 200, error="client disconnected",
                               code="client_disconnected")
        return ClosingStreamingResponse(
            events, on_close=on_close, media_type="text/event-stream",
            headers={**SSE_HEADERS, **headers})

    # -- GET /v1/models ----------------------------------------------------------

    @app.get("/v1/models")
    async def gateway_list_models(request: Request):
        request_id = new_id("req")
        try:
            auth(request, "viewer")
        except RouteError as err:
            return openai_error(err, request_id)
        return {"object": "list", "data": await gateway.list_models()}

    # -- POST /v1/chat/completions -----------------------------------------------

    @app.post("/v1/chat/completions")
    async def gateway_chat_completions(request: Request):
        request_id = new_id("req")
        log: RequestLog | None = None
        first = upstream = None
        try:
            principal = auth(request, "operator")
            body = await json_body(request)
            requested = model_name(body)
            stream = bool(body.get("stream"))
            log = gateway.start_log(
                request_id=request_id, protocol="openai_chat",
                requested_model=requested, principal=principal, stream=stream)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise RouteError(
                    400, "`messages` is required: a non-empty list.",
                    "missing_messages")
            if body.get("tools") is not None \
                    and not isinstance(body["tools"], list):
                raise RouteError(400, "`tools` must be a list.",
                                 "invalid_tools")
            if body.get("stream_options") is not None \
                    and not isinstance(body["stream_options"], dict):
                raise RouteError(400, "`stream_options` must be an object.",
                                 "invalid_stream_options")
            cache_key = body.get("prompt_cache_key")
            plan = await gateway.plan(requested, affinity=affinity_key(
                body, explicit=cache_key if isinstance(cache_key, str)
                else None), principal=principal, wake=True)
            raw = _wants_raw(request, body)
            plan.as_sent = _says_raw(request)
            options = MiddlewareOptions.for_chat_payload(
                body, raw=raw, id_seed=request_id)

            if not stream:
                completion = await while_there(
                    request, gateway.chat_completion(plan, body, log))
                out = completion
                if raw:
                    log.set_usage(_usage_from_body(completion))
                else:
                    try:
                        message = normalize_completion(completion, options)
                    except UpstreamShapeError as exc:
                        raise RouteError(502, str(exc), "upstream_error",
                                         "api_error")
                    out = apply_to_completion(completion, message)
                    log.set_usage(message.usage)
                    log.tool_calls_count = len(message.tool_calls)
                    log.tool_repairs_count = message.repairs
                response = SafeJSONResponse(out, headers=note_clamp(
                    {"x-request-id": request_id}, plan))
                gateway.finish_log(log, 200)
                return response

            client_wants_usage = bool(
                (body.get("stream_options") or {}).get("include_usage"))
            upstream = gateway.chat_stream(plan, body, log)
            first = await prime(upstream)
        except RouteError as err:
            failed(log, err)
            return openai_error(err, request_id)
        except Exception as exc:
            if upstream is not None:
                await abandon(first, upstream)
            return openai_error(crashed(log, request_id, exc), request_id)

        def openai_fail(err: RouteError) -> list[str]:
            return ["data: " + json.dumps({"error": {
                "message": err.message, "type": err.kind,
                "code": err.code}}) + "\n\n"]

        async def raw_events():
            """Pass-through: the server's events, untouched, except that
            the usage chunk the GATEWAY asked for is not forwarded to a
            client that did not ask for one."""
            usage = Usage()
            try:
                async for event in relay(first, upstream, ping_seconds):
                    if event is None:
                        yield KEEPALIVE_COMMENT
                        continue
                    gateway.mark_first_token(log)
                    data = sse_data(event)
                    chunk = None
                    if data and data.strip() != "[DONE]":
                        # A chunk that is not JSON is forwarded as it came.
                        # RecursionError is Python's answer to JSON nested
                        # too deeply to parse (about 1,000 levels), and it
                        # is not a ValueError: without it here one such
                        # chunk ended the client's stream with
                        # internal_error (review round 4).
                        from app.safe_json import safe_json_loads
                        try:
                            chunk = safe_json_loads(data)
                        except (ValueError, RecursionError):
                            chunk = None
                    if isinstance(chunk, dict):
                        if chunk.get("error"):
                            log.error, log.error_code = UPSTREAM_STREAM_ERROR
                        if isinstance(chunk.get("usage"), dict):
                            usage = Usage.from_openai(chunk["usage"])
                            if not chunk.get("choices") \
                                    and not client_wants_usage:
                                continue
                    yield event
                log.set_usage(usage)
                gateway.finish_log(log, 200, error=log.error,
                                   code=log.error_code)
            except RouteError as err:
                for text in openai_fail(err):
                    yield text
                gateway.finish_log(log, 200, failure=err)
            except (asyncio.CancelledError, GeneratorExit):
                gateway.finish_log(log, 200, error="client disconnected",
                                   code="client_disconnected")
                raise
            except Exception as exc:
                logger.exception("gateway stream %s failed", request_id)
                for text in openai_fail(internal_error(request_id)):
                    yield text
                gateway.finish_log(
                    log, 200, error=f"internal error: {type(exc).__name__}",
                    code="internal_error")

        if raw:
            events = raw_events()
        else:
            encoder = OpenAIStreamEncoder(
                fallback_id=f"chatcmpl-{request_id}",
                fallback_model=requested or (log.resolved_model or ""),
                include_usage=client_wants_usage)
            events = stream_reply(
                gateway, log, first, upstream,
                normalizer=ChatStreamNormalizer(options),
                encode=encoder.feed, fail=openai_fail,
                ping=KEEPALIVE_COMMENT, request_id=request_id)
        return streaming(events, first=first, upstream=upstream, log=log,
                         headers=note_clamp({"x-request-id": request_id},
                                            plan))

    # -- POST /v1/embeddings -----------------------------------------------------

    @app.post("/v1/embeddings")
    async def gateway_embeddings(request: Request):
        request_id = new_id("req")
        log: RequestLog | None = None
        try:
            principal = auth(request, "operator")
            body = await json_body(request)
            requested = model_name(body)
            log = gateway.start_log(
                request_id=request_id, protocol="embeddings",
                requested_model=requested, principal=principal, stream=False)
            if body.get("input") in (None, "", []):
                raise RouteError(400, "`input` is required.", "missing_input")
            # No conversation to keep near its cache: each request hashes
            # to a replica by its own id, which spreads them evenly, and a
            # saturated replica is still shed from.
            plan = await gateway.plan(requested, affinity=request_id, embeddings=True)
            out = await while_there(request, gateway.embeddings(plan, body, log))
            usage = out.get("usage") if isinstance(out, dict) else None
            tokens = usage.get("prompt_tokens") \
                if isinstance(usage, dict) else None
            if isinstance(tokens, int) and not isinstance(tokens, bool):
                log.prompt_tokens = tokens
            response = SafeJSONResponse(out,
                                    headers={"x-request-id": request_id})
            gateway.finish_log(log, 200)
            return response
        except RouteError as err:
            failed(log, err)
            return openai_error(err, request_id)
        except Exception as exc:
            return openai_error(crashed(log, request_id, exc), request_id)

    # -- POST /v1/messages (Anthropic) -------------------------------------------

    @app.post("/v1/messages")
    async def gateway_anthropic_messages(request: Request):
        request_id = new_id("req")
        message_id = new_id("msg")
        log: RequestLog | None = None
        first = upstream = None
        try:
            principal = auth(request, "operator")
            body = await json_body(request)
            requested = model_name(body)
            log = gateway.start_log(
                request_id=request_id, protocol="anthropic_messages",
                requested_model=requested, principal=principal,
                stream=body.get("stream") is True)
            try:
                translation = anthropic_to_openai(body)
            except AnthropicRequestError as exc:
                raise RouteError(exc.status, exc.message, "invalid_request")
            payload = translation.payload
            plan = await gateway.plan(requested, affinity=affinity_key(
                payload, explicit=translation.session_hint),
                principal=principal, wake=True)
            raw = plan.as_sent = _says_raw(request)
            options = MiddlewareOptions.for_chat_payload(
                payload, raw=raw, id_seed=request_id)
            headers = {"request-id": request_id, "x-request-id": request_id}
            if translation.dropped_tools:
                headers["x-manifold-dropped-tools"] = header_list(
                    translation.dropped_tools)

            if not translation.stream:
                completion = await while_there(
                    request, gateway.chat_completion(plan, payload, log))
                try:
                    canonical = normalize_completion(completion, options)
                    message = message_from_canonical(
                        canonical, message_id=message_id, model=requested,
                        stop_sequences=translation.stop_sequences)
                except (UpstreamShapeError, UnparseableToolCall) as exc:
                    raise RouteError(502, str(exc), "upstream_error",
                                     "api_error")
                log.set_usage(canonical.usage)
                log.tool_calls_count = len(canonical.tool_calls)
                log.tool_repairs_count = canonical.repairs
                response = SafeJSONResponse(message,
                                        headers=note_clamp(headers, plan))
                gateway.finish_log(log, 200)
                return response

            upstream = gateway.chat_stream(plan, payload, log)
            first = await prime(upstream)
        except RouteError as err:
            failed(log, err)
            return anthropic_error(err, request_id)
        except Exception as exc:
            if upstream is not None:
                await abandon(first, upstream)
            return anthropic_error(crashed(log, request_id, exc), request_id)

        encoder = AnthropicStreamEncoder(
            message_id=message_id, model=requested,
            stop_sequences=translation.stop_sequences)

        def anthropic_fail(err: RouteError) -> list[str]:
            kind = ("invalid_request_error"
                    if err.code == "context_length_exceeded" else "api_error")
            return encoder.error(anthropic_message(err), kind)

        events = stream_reply(
            gateway, log, first, upstream,
            normalizer=ChatStreamNormalizer(options),
            encode=encoder.feed, fail=anthropic_fail, ping=encoder.ping(),
            opening=encoder.start(),
            encoder_error=lambda: encoder.error_message,
            request_id=request_id)
        return streaming(events, first=first, upstream=upstream, log=log,
                         headers=note_clamp(headers, plan))

    @app.post("/v1/messages/count_tokens")
    async def gateway_anthropic_count_tokens(request: Request):
        """Input tokens for a Messages request. Counted by the model
        server's own tokenizer and chat template when it has a way to
        count; otherwise a deterministic estimate. The
        X-Manifold-Token-Count header says which one the number is."""
        request_id = new_id("req")
        try:
            auth(request, "viewer")
            body = await json_body(request)
            try:
                translation = anthropic_to_openai(body,
                                                  require_max_tokens=False)
            except AnthropicRequestError as exc:
                raise RouteError(exc.status, exc.message, "invalid_request")
            payload = translation.payload
            count = None
            try:
                plan = await gateway.plan(model_name(body))
                plan.as_sent = _says_raw(request)
                count = await gateway.count_tokens(plan, payload)
            except RouteError:
                count = None        # nothing to ask: estimate, and say so
            source = "tokenizer"
            if count is None:
                count = estimate_tokens(payload)
                source = "estimate"
            return SafeJSONResponse(
                {"input_tokens": count},
                headers={"request-id": request_id,
                         "x-request-id": request_id,
                         "x-manifold-token-count": source})
        except RouteError as err:
            return anthropic_error(err, request_id)
        except Exception as exc:
            return anthropic_error(crashed(None, request_id, exc),
                                   request_id)

    # -- POST /v1/responses (OpenAI Responses) -------------------------------------

    @app.post("/v1/responses")
    async def gateway_responses(request: Request):
        request_id = new_id("req")
        response_id = new_id("resp")
        created_at = int(time.time())
        log: RequestLog | None = None
        first = upstream = None
        try:
            principal = auth(request, "operator")
            body = await json_body(request)
            requested = model_name(body)
            log = gateway.start_log(
                request_id=request_id, protocol="openai_responses",
                requested_model=requested, principal=principal,
                stream=body.get("stream") is True)
            previous_id = body.get("previous_response_id")
            previous = (gateway.load_conversation(previous_id, principal)
                        if previous_id is not None else [])
            try:
                translation = responses_to_openai(
                    body, previous_messages=previous)
            except ResponsesRequestError as exc:
                raise RouteError(exc.status, exc.message, exc.code)
            payload = translation.payload
            conversation = previous + translation.new_messages
            # Said before the response starts, so `store` on the Response
            # object is what will actually happen.
            store = translation.store and gateway.can_store(conversation)
            plan = await gateway.plan(requested, affinity=affinity_key(
                payload, explicit=translation.cache_key),
                principal=principal, wake=True)
            raw = plan.as_sent = _says_raw(request)
            options = MiddlewareOptions.for_chat_payload(
                payload, raw=raw, id_seed=request_id)
            headers = {"x-request-id": request_id}
            if translation.dropped_tools:
                headers["x-manifold-dropped-tools"] = header_list(
                    translation.dropped_tools)

            def keep(assistant: dict) -> None:
                if store:
                    gateway.store_conversation(
                        response_id, principal, requested,
                        conversation + [assistant])

            if not translation.stream:
                completion = await while_there(
                    request, gateway.chat_completion(plan, payload, log))
                try:
                    canonical = normalize_completion(completion, options)
                except UpstreamShapeError as exc:
                    raise RouteError(502, str(exc), "upstream_error",
                                     "api_error")
                response = response_from_canonical(
                    canonical, response_id=response_id,
                    created_at=created_at, model=requested,
                    echo=translation.echo, store=store)
                keep(chat_message_from_canonical(canonical))
                log.set_usage(canonical.usage)
                log.tool_calls_count = len(canonical.tool_calls)
                log.tool_repairs_count = canonical.repairs
                out = SafeJSONResponse(response,
                                   headers=note_clamp(headers, plan))
                gateway.finish_log(log, 200)
                return out

            upstream = gateway.chat_stream(plan, payload, log)
            first = await prime(upstream)
        except RouteError as err:
            failed(log, err)
            return openai_error(err, request_id)
        except Exception as exc:
            if upstream is not None:
                await abandon(first, upstream)
            return openai_error(crashed(log, request_id, exc), request_id)

        encoder = ResponsesStreamEncoder(
            response_id=response_id, created_at=created_at,
            model=requested, echo=translation.echo, store=store)

        def responses_fail(err: RouteError) -> list[str]:
            # Codex retries a failed response unless the code says the same
            # request can never work.
            code = ("context_length_exceeded"
                    if err.code == "context_length_exceeded"
                    else "server_error")
            return encoder.error(err.message, code)

        def on_finish(seen: list) -> None:
            if any(isinstance(item, Finish) for item in seen):
                keep(_assistant_from_events(seen))

        events = stream_reply(
            gateway, log, first, upstream,
            normalizer=ChatStreamNormalizer(options),
            encode=encoder.feed, fail=responses_fail,
            ping=KEEPALIVE_COMMENT, opening=encoder.start(),
            on_finish=on_finish, request_id=request_id)
        return streaming(events, first=first, upstream=upstream, log=log,
                         headers=note_clamp(headers, plan))


def _assistant_from_events(events: list) -> dict:
    """The assistant turn a finished stream produced, as the chat message
    a later request replays (the Responses conversation store)."""
    from .gateway_middleware import ReasoningDelta, TextDelta
    reasoning = "".join(e.text for e in events
                        if isinstance(e, ReasoningDelta))
    content = "".join(e.text for e in events if isinstance(e, TextDelta))
    calls = [e.call for e in events if isinstance(e, ToolCallEvent)]
    message: dict = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": call.arguments}}
            for call in calls]
    elif message["content"] is None:
        message["content"] = ""
    return message
