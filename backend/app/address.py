"""Where the app answers, and how its other programs find it (Phase 216).

Port 8000 is what every guide says, and it is often somebody else's: Unreal
Editor takes it, so do many development servers. The app then showed that
program in its window, and handed it Manifold's token in the address. Now it
takes the next free port and writes down which.

One file in the data folder, `running.json`, does two things. Its content is
the address, for what else runs out of this folder: the MCP bridge, the
doctor, the terminal agent, and the app when it is opened a second time. And
the backend holds a lock on it for as long as it lives. Two backends on one
database would both start its queued jobs and both end its idle machines, and
with only one port to be had, that could not happen by accident. The operating
system lets go of the lock when the process ends, however it ends.

Standard library only: the bridge pays for every import at its start.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

HOST = "127.0.0.1"
USUAL_PORT = 8000
PORTS = range(USUAL_PORT, USUAL_PORT + 20)

# Windows does not let anybody read what is locked. So the lock is on a byte
# far behind the text.
_LOCKED_BYTE = 1 << 30


def _file(data_root: Path) -> Path:
    # Mock mode has a database of its own, and nobody may be sent there who
    # looks for the real one.
    mock = os.environ.get("MANIFOLD_MOCK") == "1"
    return data_root / ("running-mock.json" if mock else "running.json")


def hold(data_root: Path) -> BinaryIO | None:
    """The lock on this data folder, or None when another backend has it.
    Keep what it returns: closing it lets go."""
    data_root.mkdir(parents=True, exist_ok=True)
    file = open(_file(data_root), "ab+", buffering=0)
    try:
        if sys.platform == "win32":
            import msvcrt
            file.seek(_LOCKED_BYTE)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        file.close()
        return None
    except OSError:
        pass        # a disk without locks (some network drives): as before
    say(file, "")   # until the port is known; the last run's is not ours
    return file


def say(file: BinaryIO, url: str) -> None:
    """Write down where we answer. "" is nowhere."""
    file.seek(0)
    file.truncate()
    if url:
        file.write(json.dumps({"url": url, "pid": os.getpid()}).encode())


def written(data_root: Path) -> dict:
    """{"url", "pid"} of the backend of this data folder. Empty when it was
    quit, and one that was killed leaves its last address behind."""
    try:
        found = json.loads(_file(data_root).read_text(encoding="utf-8"))
        return found if isinstance(found["url"], str) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def expected_url(data_root: Path) -> str:
    """Where the backend of this data folder should answer: what the
    environment says, else what it wrote down, else the usual port."""
    port = os.environ.get("MANIFOLD_PORT")
    app = "" if port else written(data_root).get("url")
    return (os.environ.get("MANIFOLD_API_URL") or app
            or f"http://{HOST}:{port or USUAL_PORT}")


def is_manifold(port: int, seconds: float = 3.0) -> bool:
    """Whether Manifold answers there. Asked without the token."""
    asked = http.client.HTTPConnection(HOST, port, timeout=seconds)
    try:
        asked.request("GET", "/health")
        said = json.loads(asked.getresponse().read(10_000))
        return isinstance(said, dict) and said.get("status") == "ok" and "mock" in said
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        asked.close()


def _in_use(port: int) -> bool:
    # Asked, not tried: macOS and Windows let us have 127.0.0.1 beside a
    # program that has the port on every address. And `localhost` is ::1
    # first for many clients.
    for host in (HOST, "::1"):
        try:
            socket.create_connection((host, port), timeout=0.4).close()
            return True
        except OSError:
            pass
    return False


def take_port(ports: Sequence[int] = PORTS) -> socket.socket:
    """The first of `ports` that nobody uses, ours from here on."""
    for port in ports:
        if _in_use(port):
            continue
        ours = socket.socket()
        if sys.platform != "win32":     # there it would share the port
            ours.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            ours.bind((HOST, port))
            return ours
        except OSError:
            ours.close()
    raise OSError(f"port {ports[0]} is in use" if len(ports) == 1 else
                  f"every port from {ports[0]} to {ports[-1]} is in use")


def hold_or_find(data_root: Path, patience: float = 100.0) -> tuple[BinaryIO | None, str]:
    """(the lock, "") for the backend of this data folder, or (None, where it
    answers) when there is one. One that is still starting is waited for, and
    one that is just stopping is taken over from: a quit may take 90 seconds."""
    end = time.monotonic() + patience
    while True:
        lock = hold(data_root)
        if lock is not None:
            return lock, ""
        there = written(data_root)
        url = there.get("url", "")
        if url and is_manifold(int(url.rsplit(":", 1)[1])):
            return None, url
        if time.monotonic() > end:
            raise TimeoutError(
                f"Manifold runs already (process {there.get('pid', 'unknown')}) and "
                f"does not answer. End that process, then start Manifold again.")
        time.sleep(0.25)
