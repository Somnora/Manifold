"""Showing a folder of this computer in its file manager (Phase 495).

Manifold copies files to the computer that it runs on: a job's results, and what
it saves before a machine is ended. The pages show where they are and offer this,
to somebody who is at that computer. Only such folders are shown, and none is
ever started: on a Mac a folder can be a program.
"""

import asyncio
import os
import shutil
import sys
from pathlib import Path

from .config import for_programs

# A file manager that was not open yet can go on running as what we started.
# After this long it is there.
STARTED_SECONDS = 5.0


class NotShown(Exception):
    """In words for whoever pressed the button."""


def file_manager() -> str | None:
    """What this computer shows folders in. None: it has nothing for that, as a
    server without a screen."""
    if sys.platform == "darwin":
        return "Finder"
    if sys.platform == "win32":
        return "File Explorer"
    env = for_programs()
    screen = env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")
    return "the file manager" if screen and shutil.which("xdg-open", path=env["PATH"]) else None


def ours(folder: str, places: list[str]) -> Path:
    """`folder`, when it is in one of the places that Manifold copies files to."""
    try:
        path = Path(folder).resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        raise NotShown(f"{folder} is not there any more.") from None
    if not path.is_dir():
        raise NotShown(f"{folder} is not a folder.")
    if not any(path.is_relative_to(Path(place).expanduser().resolve()) for place in places):
        raise NotShown(f"{folder} is not a folder that Manifold copies files to.")
    return path


async def show(path: Path) -> None:
    if sys.platform == "win32":
        await asyncio.to_thread(os.startfile, path)
        return
    # -R points at it in Finder. Without it a folder named x.app would be started.
    command = ["/usr/bin/open", "-R"] if sys.platform == "darwin" else ["xdg-open"]
    env = for_programs()
    program = shutil.which(command[0], path=env["PATH"])
    if program is None:
        raise NotShown(f"There is no {command[0]} on this computer.")
    process = await asyncio.create_subprocess_exec(
        program, *command[1:], str(path), env=env, start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL)
    try:
        code = await asyncio.wait_for(process.wait(), STARTED_SECONDS)
    except TimeoutError:
        return
    if code != 0:
        raise NotShown(f"{file_manager() or command[0]} did not open {path}.")
