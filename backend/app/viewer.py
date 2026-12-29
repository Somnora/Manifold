"""What a login gets that may only look (Phase 413).

A viewer reads the commands and logs of others: of jobs, of agent sessions, in the
records of runs, in the audit log. A key in one of them would let them do what their
role does not. So the filter of redact.py goes over every answer that a viewer gets,
here and not in the routes: a new one cannot forget it. Whoever may run commands on a
machine reads everything as it is.

What the filter does not know stays, and so does a key that a model writes in several
pieces while somebody watches (`/harness/sessions/{id}/events`). The finished text is
filtered as a whole."""

from __future__ import annotations

import asyncio
import json

from .redact import live_env_secrets, redact_secrets, redact_value

_WHOLE = ("application/json", "text/markdown", "text/plain")
_STREAM = "text/event-stream"
_LARGE = 100_000        # bytes; a larger answer is filtered beside the event loop


def without_secrets(text: str) -> tuple[str, int]:
    """An answer as a viewer reads it, and how much was taken out."""
    own = live_env_secrets()
    try:
        said, count = redact_value(json.loads(text), extra_secrets=own)
    except (ValueError, RecursionError):
        return redact_secrets(text, extra_secrets=own)
    return (json.dumps(said, ensure_ascii=False, separators=(",", ":")) if count else text), count


def _event(line: str) -> str:
    """One line of a stream. Its data is JSON."""
    if not line.startswith("data:"):
        return line
    data = line[5:].lstrip(" ")
    said, count = without_secrets(data)
    return f"data: {said}" if count else line


class ForAViewer:
    """The `send` of one answer to a viewer. ASGI, as the middleware that uses it."""

    def __init__(self, send):
        self._send = send
        self._kind = ""
        self._start: dict | None = None
        self._body: list[bytes] = []

    async def __call__(self, message) -> None:
        if message["type"] == "http.response.start":
            headers = dict(message.get("headers") or [])
            self._kind = headers.get(b"content-type", b"").decode("latin-1").split(";")[0]
            if self._kind in _WHOLE:        # its length is only known at the end
                self._start = message
                return
        elif message["type"] == "http.response.body":
            if self._start is not None:
                return await self._whole(message)
            if self._kind == _STREAM:
                lines = message.get("body", b"").decode("utf-8", "surrogateescape").split("\n")
                message = {**message, "body": "\n".join(map(_event, lines)).encode(
                    "utf-8", "surrogateescape")}
        await self._send(message)

    async def _whole(self, message) -> None:
        self._body.append(message.get("body", b""))
        if message.get("more_body"):
            return
        body = b"".join(self._body)
        try:
            text = body.decode("utf-8")
            said, count = (await asyncio.to_thread(without_secrets, text)
                           if len(body) > _LARGE else without_secrets(text))
        except UnicodeDecodeError:
            count = 0
        start, self._start = self._start, None
        if count:
            body = said.encode("utf-8", "surrogatepass")
            start = {**start, "headers": [
                *((name, value) for name, value in start["headers"]
                  if name.lower() != b"content-length"),
                (b"content-length", str(len(body)).encode()),
                (b"x-manifold-redacted", str(count).encode())]}
        await self._send(start)
        await self._send({"type": "http.response.body", "body": body})
