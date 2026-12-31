"""A file on its way to or from a filesystem while no machine runs (Phase 507).

The bytes pass through between the browser and Lambda's S3 adapter and are
kept nowhere here. When the line to Lambda is gone, the piece that did not get
through is asked for again, and the browser notices nothing but the wait.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from fastapi.concurrency import run_in_threadpool

from .job_files import NotComplete
from .storage import Reading, StorageClient, StorageError, StoredFile

log = logging.getLogger(__name__)

# S3 takes 10,000 parts for a file, each of 5 MB at least but for the last.
# One is in memory at a time.
PART_BYTES = 16 * 1024 * 1024
MOST_PARTS = 9_000
PIECE_BYTES = 1024 * 1024       # of a download
# Five minutes at least for a piece that does not get through. Counted, not
# timed: a computer that slept meanwhile would find the time over.
TRIES = 60
PAUSE_SECONDS = 5.0


class AlreadyThere(Exception):
    def __init__(self, file: StoredFile):
        super().__init__(file.key)
        self.file = file


async def _patiently(act, *args):
    for tries_left in reversed(range(TRIES)):
        try:
            return await run_in_threadpool(act, *args)
        except StorageError as exc:
            # "no_address" too: without a network no name is found.
            if exc.kind not in ("silent", "no_address") or not tries_left:
                raise
        await asyncio.sleep(PAUSE_SECONDS)


async def receive(storage: StorageClient, key: str, chunks: AsyncIterator[bytes],
                  total: int, *, replace: bool) -> None:
    """Put the `total` bytes there. The file has its name when all of it has
    arrived, and one that has the name now stays until then."""
    # Not patiently: whoever began is told at once what is wrong.
    before = await run_in_threadpool(storage.look, key)
    if before and not replace:
        raise AlreadyThere(before)
    parts = _parts(chunks, total)
    if total <= PART_BYTES:
        await _patiently(storage.put, key, b"".join([part async for part in parts]))
    else:
        await _in_parts(storage, key, parts, total, before)
    now = await _patiently(storage.look, key)
    if now is None or now.size_bytes != total:
        raise StorageError("refused", (
            f"Lambda's file access took all {total} bytes, but now it says that "
            f"{f'{key} has {now.size_bytes}' if now else f'there is no {key}'}."))


async def _in_parts(storage: StorageClient, key: str, parts: AsyncIterator[bytes],
                    total: int, before: StoredFile | None) -> None:
    upload = await _patiently(storage.begin, key)
    try:
        marks: list[str] = []
        async for part in parts:
            marks.append(await _patiently(storage.put_part, key, upload, len(marks) + 1, part))
        try:
            await _patiently(storage.finish, key, upload, marks)
        except StorageError:
            # The answer may have been lost and not the file.
            now = await run_in_threadpool(storage.look, key)
            if now is None or now == before or now.size_bytes != total:
                raise
    except BaseException:
        try:
            await run_in_threadpool(storage.give_up, key, upload)
        except StorageError as exc:
            log.warning("The parts of an upload that ended early may still be at Lambda, "
                        "where no list of files shows them: %s", exc)
        raise


async def _parts(chunks: AsyncIterator[bytes], total: int) -> AsyncIterator[bytes]:
    size = max(PART_BYTES, -(-total // MOST_PARTS))
    part, arrived = bytearray(), 0
    async for chunk in chunks:
        arrived += len(chunk)
        if arrived > total:
            raise NotComplete(f"more than its {total} bytes arrived")
        part += chunk
        while len(part) >= size:
            yield bytes(part[:size])
            del part[:size]
    if arrived != total:
        raise NotComplete(f"{arrived} of its {total} bytes arrived")
    if part:
        yield bytes(part)


class Download:
    """A file as it comes. After a break it goes on where it stopped."""

    def __init__(self, storage: StorageClient, key: str):
        """KeyError or StorageError when it cannot be had. Asks Lambda, so it
        is made in a thread."""
        self._storage, self._key = storage, key
        self._reading: Reading | None = storage.read(key)
        self.total, self._mark = self._reading.total, self._reading.mark
        self._at = 0

    @property
    def mark(self) -> str:
        """Another one when the file was changed."""
        return self._mark

    def go_on(self, at: int) -> None:
        """The first `at` bytes arrived earlier."""
        self.close()
        self._at = at

    async def pieces(self) -> AsyncIterator[bytes]:
        try:
            while self._at < self.total:
                yield await _patiently(self._next)
        finally:
            self.close()

    def close(self) -> None:
        if self._reading:
            self._reading.close()
            self._reading = None

    def _next(self) -> bytes:
        if self._reading is None:
            self._reading = self._storage.read(self._key, self._at)
        try:
            if (self._reading.total, self._reading.mark) != (self.total, self._mark):
                raise StorageError("refused", f"{self._key} was changed while it was read.")
            piece = self._reading.read(PIECE_BYTES)
            if not piece:
                raise StorageError("silent", f"{self._key} broke off at byte {self._at}.")
        except StorageError:
            self.close()
            raise
        self._at += len(piece)
        return piece
