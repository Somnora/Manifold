"""A request that comes twice is carried out once (Phase 426).

Whoever asks for a machine and gets no answer cannot tell whether the request
arrived. Asked again, it became a second machine that costs money. So a client
can send a name of its own choice along (the header `Idempotency-Key`), and
the same name when it asks again. The first request is carried out. Each later
one gets the answer of the first, marked with `Idempotent-Replayed: true`,
also after Manifold was started again. When the first never got to its end the
later one is told so, and nothing is started.

A name counts for one caller and one address. `/v1` is left out: its answers
are streams, and a model asked twice may well say something else.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3

from .auth import current_principal

logger = logging.getLogger("manifold.once")

# No route that starts something answers with nearly as much.
LONGEST_ANSWER = 1_000_000

CUT_OFF = (
    "This was asked before, and that request never got to its end: Manifold was "
    "probably closed meanwhile. What it asked for may exist all the same, so look "
    "for it first (instances, launches, jobs). Nothing was started now. Asked once "
    "more, it is carried out.")

Answer = tuple[int, str]        # the HTTP status and the JSON text


class Once:
    """Pure ASGI, inside the token check: it needs to know who asks."""

    def __init__(self, app, db):
        self.app, self._db = app, db
        self._at_work: dict[str, asyncio.Future[Answer | None]] = {}

    async def __call__(self, scope, receive, send):
        name = _name(scope)
        if not name:
            return await self.app(scope, receive, send)
        if name in self._at_work:
            answer = await asyncio.shield(self._at_work[name])
        else:
            row = self._look(name)
            if row is None:
                return await self._first(name, scope, receive, send)
            answer = None if row["answer"] is None else (row["status"], row["answer"])
        await _say(send, answer or (409, json.dumps({"detail": CUT_OFF})))

    async def _first(self, name: str, scope, receive, send) -> None:
        at_work = self._at_work[name] = asyncio.get_running_loop().create_future()
        status, said, answer = 0, bytearray(), None

        async def listen(message):
            nonlocal status, answer
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and len(said) <= LONGEST_ANSWER:
                said.extend(message.get("body", b""))
                if not message.get("more_body") and len(said) <= LONGEST_ANSWER:
                    # Before it is sent: the client may be gone by now.
                    answer = (status, said.decode("utf-8", "replace"))
                    self._keep(name, answer)
            await send(message)

        try:
            await self.app(scope, receive, listen)
        finally:
            del self._at_work[name]
            at_work.set_result(answer)

    # A full disk must not keep anybody from a launch: then only what is still
    # at work is recognised.

    def _look(self, name: str) -> dict | None:
        """The request that had this name before, or None after writing down
        that this is the first."""
        try:
            row = self._db.asked_once(name)
            if row is None:
                self._db.ask_once(name)
            return row
        except sqlite3.Error:
            logger.warning("a request could not be written down", exc_info=True)
            return None

    def _keep(self, name: str, answer: Answer) -> None:
        try:
            self._db.answer_once(name, *answer)
        except sqlite3.Error:
            logger.warning("an answer could not be written down", exc_info=True)


def _name(scope) -> str:
    """What to know a request by; "" when it carries no name."""
    if scope["type"] != "http" or scope["method"] != "POST" or (
            scope["path"].startswith("/v1/")):
        return ""
    key = next((value for header, value in scope["headers"]
                if header == b"idempotency-key"), b"")
    if not key.strip():
        return ""
    whole = b"\n".join((current_principal().encode(), scope["path"].encode(),
                        scope["query_string"], key))
    return hashlib.sha256(whole).hexdigest()


async def _say(send, answer: Answer) -> None:
    status, text = answer
    body = text.encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"idempotent-replayed", b"true")]})
    await send({"type": "http.response.body", "body": body})
