"""Signing in to Google from the app (Phase 476).

Google has no key to paste. Manifold uses the login of Google's own program,
gcloud, and that login runs out every few weeks. The command that renews it
opens Google's page in this computer's browser and waits until somebody is
through with it; this starts that command for whoever has no terminal open.
What it writes is read again with the next question to Google. Nothing here
ever sees it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
from collections import deque
from collections.abc import Callable

from .config import for_programs

logger = logging.getLogger("manifold.google_login")

COMMAND = ("auth", "application-default", "login")
# How long the page may stay open. gcloud itself would wait for ever.
WAIT_SECONDS = 600.0


def installed() -> str | None:
    """Where gcloud is on this computer."""
    return shutil.which("gcloud", path=for_programs()["PATH"])


class GoogleLogin:
    def __init__(self, on_done: Callable[[], None], *, wait: float = WAIT_SECONDS):
        self.state = "idle"                 # then "waiting", "done" or "failed"
        self.problem: str | None = None     # why it failed
        self._on_done = on_done
        self._wait = wait
        self._running: asyncio.Task | None = None
        self._one_at_a_time = asyncio.Lock()

    async def start(self, program: str) -> None:
        """Open Google's page. Once more for somebody who closed it: the one
        before is ended first."""
        async with self._one_at_a_time:
            await self._end()
            self.state, self.problem = "waiting", None
            self._running = asyncio.create_task(self._sign_in(program))

    async def stop(self) -> None:
        async with self._one_at_a_time:
            await self._end()

    async def _end(self) -> None:
        running, self._running = self._running, None
        if running is not None:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        if self.state == "waiting":
            self.state = "idle"

    async def _sign_in(self, program: str) -> None:
        said: deque[str] = deque(maxlen=20)
        try:
            async with asyncio.timeout(self._wait):
                code = await _run(program, said)
        except TimeoutError:
            problem = f"Nobody signed in within {self._wait / 60:.0f} minutes."
        except OSError as exc:
            problem = f"gcloud could not be started: {exc.strerror or exc}."
        else:
            problem = None if code == 0 else _why(said)
        if problem is None:
            self._on_done()
        else:
            logger.warning("signing in to Google did not work: %s", problem)
        self.state, self.problem = "failed" if problem else "done", problem


async def _run(program: str, said: deque[str]) -> int:
    """gcloud's exit code. It is ended when nobody waits for it any more."""
    process = await asyncio.create_subprocess_exec(
        program, *COMMAND, env=for_programs(),
        stdin=asyncio.subprocess.DEVNULL,       # it must not wait for a "y"
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        start_new_session=True)
    try:
        async for line in process.stdout:
            if text := line.decode(errors="replace").strip():
                said.append(text)
        return await process.wait()
    finally:
        if process.returncode is None:
            _kill(process)
            await process.wait()


def _kill(process: asyncio.subprocess.Process) -> None:
    """gcloud is a script that starts Python: end both."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass


def _why(said: deque[str]) -> str:
    """What gcloud gave as the reason: its last line that begins with ERROR."""
    errors = [line for line in said if line.startswith("ERROR:")]
    if not errors:
        return "gcloud ended without saying why."
    reason = errors[-1].removeprefix("ERROR:").strip()
    if reason.startswith("("):              # (gcloud.auth.application-default.login)
        reason = reason.partition(")")[2].strip()
    # What it says when the person pressed Cancel on Google's page.
    if "missing_code" in reason or "access_denied" in reason:
        return ("Google gave no permission: the sign-in was cancelled on its "
                "page, or not finished there.")
    return f"gcloud said: {reason[:300]}"
