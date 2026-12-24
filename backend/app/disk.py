"""Writing to this computer's disk, which can be full.

A full disk must not empty a file that is being written again, stop a machine
from being ended, or be filled to the last byte by Manifold itself.
"""

from __future__ import annotations

import errno
import hashlib
import os
import secrets
import shutil
import sqlite3
import stat
from pathlib import Path
from typing import Any

from .data_safety import describe_size

# What a long copy to this computer leaves free. macOS itself, and Manifold's
# own database, need some room to go on.
KEEP_FREE_BYTES = 512 * 1024 * 1024

DISK_FULL = ("The disk of the computer that Manifold runs on is full, so "
             "Manifold could not write down what it was doing. Free some space "
             "there. Then look whether this was done before you try again.")


def disk_is_full(exc: BaseException) -> bool:
    """Did this fail because there is no room left on this computer?"""
    if isinstance(exc, sqlite3.OperationalError):
        # The low byte: SQLite puts details of an error above it.
        return (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF == sqlite3.SQLITE_FULL
    return (isinstance(exc, OSError)
            and exc.errno in (errno.ENOSPC, errno.EDQUOT))


def keep_room(folder: Path, coming: int = 0) -> None:
    """Call before a long copy into `folder` with the bytes that are coming,
    and between two pieces of it: raises, as a full disk does, while there is
    still a little room."""
    can_be_used = shutil.disk_usage(folder).free - KEEP_FREE_BYTES
    if can_be_used < 0:
        raise OSError(errno.ENOSPC, "less than 0.5 GB is free on this computer")
    if coming > can_be_used:
        raise OSError(errno.ENOSPC, (
            f"{describe_size(coming)} more would have to fit on this computer, "
            f"and {describe_size(can_be_used)} can be used"))


def hash_file(path: Path) -> tuple[Any, int]:
    """(SHA-256 hasher, size) of what is in a file; of nothing when there is
    none. For a thread: a large one takes seconds."""
    hasher = hashlib.sha256()
    size = 0
    if path.is_file():
        with open(path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
                size += len(chunk)
    return hasher, size


def replace_file(path: Path, text: str) -> None:
    """Write `text` to `path` in one step: a temporary file in the same
    folder, then os.replace. A write that fails part way (a full disk)
    leaves the old file whole: writing in place would already have emptied
    it. That matters most for .env, with the API token every agent config
    uses, and for the user's own ~/.ssh/config.

    - The temporary file is created with the old file's permissions (0600
      for a new file) from the first byte: .env holds secrets, and a file
      created with the umask's 0644 and narrowed afterwards was readable by
      other users for a moment.
    - A symlinked .env keeps its link: the file it points to is replaced.
    - When no file can be created next to .env (a read-only folder holding
      a writable .env), it is written in place, as before round 8."""
    target = Path(os.path.realpath(path))
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        mode = 0o600
    data = text.encode("utf-8")
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, mode)      # the umask can only narrow `mode`
    except PermissionError:
        with open(target, "wb") as handle:
            handle.write(data)
        return
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, mode)             # exactly the old file's mode
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
