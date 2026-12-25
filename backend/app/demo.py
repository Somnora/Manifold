"""The demo, started and ended from the app (Phase 211).

`manifold-backend --demo` (desktop.py) shows the product with invented
machines, in a process, on a port and in a folder of its own. This starts that
program for somebody who has no terminal open. It ends when it is told to,
when Manifold stops, and also when Manifold is killed: its stdin is a pipe from
us, and the demo stops when that closes (`_watch_parent` in desktop.py).

It is started without the keys from .env, which are in our environment. With
them, the paid models that the person uses would be there to choose.
"""

from __future__ import annotations

import asyncio
import logging
import re
import webbrowser
from collections import deque

from .config import STARTED_WITH

logger = logging.getLogger("manifold.demo")

# The first start of a packaged program is slow: macOS checks every file of it.
START_SECONDS = 120
STOP_SECONDS = 10
_URL = re.compile(r"The Manifold demo is at (http://127\.0\.0\.1:\d+)")


class DemoError(Exception):
    """The demo did not start. Says why, for the page."""


class Demo:
    def __init__(self, argv: list[str] | None, *, cwd: str | None = None):
        self._argv = argv           # None: a checkout, which has no such program
        self._cwd = cwd
        self._process: asyncio.subprocess.Process | None = None
        self._url: str | None = None
        self._said: deque[str] = deque(maxlen=20)
        self._reading: asyncio.Task | None = None
        self._one_at_a_time = asyncio.Lock()

    @property
    def url(self) -> str | None:
        """Where it is, while it runs."""
        alive = self._process is not None and self._process.returncode is None
        return self._url if alive else None

    async def start(self) -> str:
        """Start it, or show the one that runs. It opens the browser itself."""
        if self._argv is None:
            raise DemoError("A checkout has no demo of its own. Start the backend "
                            "in mock mode instead (README, \"Try it\").")
        async with self._one_at_a_time:
            if self.url:
                await asyncio.to_thread(webbrowser.open, self.url)
                return self.url
            self._url = None
            self._said.clear()
            self._process = await asyncio.create_subprocess_exec(
                *self._argv, cwd=self._cwd,
                env={**STARTED_WITH, "MANIFOLD_DEMO_OF_THE_APP": "1"},
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT)
            ready = asyncio.get_running_loop().create_future()
            self._reading = asyncio.create_task(self._read(self._process, ready))
            try:
                self._url = await asyncio.wait_for(ready, START_SECONDS)
            except asyncio.TimeoutError:
                await self._end()
                raise DemoError(f"The demo did not start within {START_SECONDS} "
                                f"seconds.") from None
            except asyncio.CancelledError:      # Manifold stops meanwhile
                await self._end()
                raise
            if self._url is None:
                await self._end()
                logger.warning("the demo did not start: %s", " | ".join(self._said))
                raise DemoError("The demo did not start. " + (
                    self._said[-1] if self._said else "It said nothing."))
            return self._url

    async def _read(self, process: asyncio.subprocess.Process,
                    ready: asyncio.Future) -> None:
        # To its end: a program whose output nobody takes stands still.
        async for line in process.stdout:
            text = line.decode(errors="replace").strip()
            if text:
                self._said.append(text[:300])
            if (found := _URL.search(text)) and not ready.done():
                ready.set_result(found[1])
        if not ready.done():
            ready.set_result(None)

    async def stop(self) -> None:
        async with self._one_at_a_time:
            await self._end()

    async def _end(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.returncode is None:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), STOP_SECONDS)
            except asyncio.TimeoutError:
                logger.warning("the demo did not end when asked; killing it")
                process.kill()
                await process.wait()
        # Not waited for: a browser that the demo opened may hold its output.
        if self._reading is not None:
            self._reading.cancel()
