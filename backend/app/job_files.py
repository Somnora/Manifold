"""The files that a job brings along from this computer (Phase 491).

Most jobs read a file from the filesystem: a script, a dataset, a config. Only a
running machine could put one there. So a job that gets a machine of its own had
to rely on what an earlier machine had left, and one whose file was not there
said so after the machine had been paid for.

Now the file is sent to Manifold first and kept here, beside the database, until
the job is over. The dispatcher puts it on the filesystem before it looks for
what the job needs (Dispatcher._bring_files).

A kept file is named by its own SHA-256, so nothing about it has to be written
down anywhere else, and nobody can guess the name of somebody else's.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import secrets
import time
from pathlib import Path
from typing import AsyncIterator, Iterable

from .disk import keep_room

_NAME = re.compile(r"[0-9a-f]{16}-([0-9a-f]{64})")
_COMING = ".coming"

# A file that no job took. Its page was closed, or the job was refused.
WAITS_SECONDS = 24 * 3600.0
# Looked at again after so many bytes: is there still room on this computer?
_LOOK_EVERY = 64 * 1024 * 1024


class NotComplete(Exception):
    """What came in is not as long as was announced."""


def place(path: str) -> str:
    """Where on the filesystem a file goes, below its root. ValueError with the
    reason for a place that is none."""
    if not path or path.startswith("/") or ".." in path.split("/"):
        raise ValueError("it must be a path below the root of the filesystem, "
                         "like datasets/rows.jsonl")
    if any(ord(c) < 32 or ord(c) == 127 for c in path):
        raise ValueError("it has a character in it that no path should have")
    where = posixpath.normpath(path)
    if where == ".":
        raise ValueError("that is the root of the filesystem itself")
    return where


# Where the bundled templates read and write (a test compares them).
SHARED = frozenset({"cache", "configs", "data", "datasets", "models", "outputs", "scripts",
                    "smoke", "specs", "synthesized", "transcripts"})


def folder_place(path: str) -> str:
    """The same for a folder. What has its name there already gets another one,
    and that must not be a folder that every job uses."""
    where = place(path)
    if where in SHARED:
        raise ValueError(f"all jobs share the folder {where}, and this one would take its "
                         f"place. Give it a name in there, like {where}/project")
    return where


def earlier_name(path: str) -> str:
    """The name that a file or folder gets when another one takes its place."""
    stem, ending = posixpath.splitext(path)
    return f"{stem}-before-{time.strftime('%Y%m%d-%H%M%S')}{ending}"


def sha256_of_the_first(file: Path, size: int) -> str:
    """For a thread: a large file takes seconds."""
    hasher = hashlib.sha256()
    with open(file, "rb") as handle:
        while size and (chunk := handle.read(min(size, 1024 * 1024))):
            hasher.update(chunk)
            size -= len(chunk)
    return hasher.hexdigest()


class JobFiles:
    def __init__(self, folder: Path):
        self.folder = folder

    @classmethod
    def beside(cls, db_path: str) -> "JobFiles":
        """The demo has a database of its own in the same folder, and must not
        clear away what the jobs of the real one wait for."""
        db = Path(db_path)
        return cls(db.with_name(f"{db.stem}-job-files"))

    async def keep(self, chunks: AsyncIterator[bytes], total: int) -> dict:
        """Write down a file of `total` bytes. Raises OSError as a full disk
        does, before this computer has no room left at all."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        keep_room(self.folder, total)
        name = secrets.token_hex(8)
        coming = self.folder / (name + _COMING)
        hasher, size, looked = hashlib.sha256(), 0, 0
        try:
            # Only for the user of this computer: it may be a file with keys.
            fd = os.open(coming, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | getattr(os, "O_BINARY", 0), 0o600)
            with os.fdopen(fd, "wb") as handle:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > total:
                        break
                    if size - looked >= _LOOK_EVERY:
                        keep_room(self.folder, total - size)
                        looked = size
                    handle.write(chunk)
                    hasher.update(chunk)
            if size != total:
                raise NotComplete(f"{'more than ' if size > total else ''}{min(size, total)} "
                                  f"of its {total} bytes arrived")
            digest = hasher.hexdigest()
            os.replace(coming, self.folder / f"{name}-{digest}")
        finally:
            coming.unlink(missing_ok=True)
        return {"id": f"{name}-{digest}", "bytes": size, "sha256": digest}

    def find(self, file_id: str) -> Path | None:
        """Where it is, or None when it is not kept (any more)."""
        path = self.folder / file_id
        return path if _NAME.fullmatch(file_id) and path.is_file() else None

    def facts(self, file_id: str) -> dict | None:
        """{id, bytes, sha256}, as `keep` said them."""
        path = self.find(file_id)
        if path is None:
            return None
        return {"id": file_id, "bytes": path.stat().st_size,
                "sha256": _NAME.fullmatch(file_id)[1]}

    def any(self) -> bool:
        return self.folder.is_dir() and any(self.folder.iterdir())

    def clear_away(self, needed: Iterable[str], over: Iterable[str]) -> None:
        """Delete the files of jobs that are `over`, except what another job
        still needs. One that no job has taken yet stays for a day, and so does
        one that is still coming."""
        needed, over = set(needed), set(over)
        for file in list(self.folder.iterdir()):
            ours = _NAME.fullmatch(file.name) or file.name.endswith(_COMING)
            if not ours or file.name in needed:
                continue
            if file.name in over or time.time() - file.stat().st_mtime > WAITS_SECONDS:
                file.unlink(missing_ok=True)
