"""The folders of a filesystem, for the Storage page (Phase 647).

Lambda's storage knows files with long names and no folders. This says what lies
in one folder and how much is in each folder below it, and deletes a whole one.
"""

from __future__ import annotations

import posixpath
import tarfile
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise
from threading import Event

from fastapi.concurrency import run_in_threadpool

from .data_safety import launch_of_backup
from .storage import LIST_LIMIT, StorageClient, StorageError, StoredFile
from .storage_transfer import Download

AT_ONCE = 8     # files that are deleted at the same time


@dataclass
class Folder:
    name: str
    # None: it has more files than are counted.
    files: int | None = None
    size_bytes: int | None = None
    last_modified: str | None = None


def one_level(listed: list[StoredFile], folder: str) -> tuple[list[Folder], list[StoredFile]]:
    """The folders right in `folder` ("" or "a/b/") with what is in them, and its
    own files. `listed` is everything whose name begins with `folder`."""
    folders: dict[str, Folder] = {}
    files = []
    for file in listed:
        name, below, rest = file.key[len(folder):].partition("/")
        if not below:
            if name:
                files.append(file)
            continue        # the mark of the folder itself
        found = folders.setdefault(name, Folder(name, 0, 0, file.last_modified))
        found.last_modified = max(found.last_modified, file.last_modified)
        if rest and not rest.endswith("/"):     # no mark of an empty folder
            found.files += 1
            found.size_bytes += file.size_bytes
    return list(folders.values()), files


def look_in(storage: StorageClient, folder: str, text: str = "") -> dict:
    """What lies in a folder; with `text` every file below it that has that in its
    name. `only_first` says that there is more than was looked at."""
    listed = storage.list_files(folder, LIST_LIMIT + 1)
    cut = len(listed) > LIST_LIMIT
    if wanted := text.strip().lower():
        folders, files = [], [f for f in listed[:LIST_LIMIT]
                              if wanted in f.key[len(folder):].lower() and not f.key.endswith("/")]
    else:
        folders, files = one_level(listed, folder)
        if cut:
            # The files come in the order of their names, so the folder in which
            # the list ends is not counted to its end, and those after it are missing.
            ends_in = listed[-1].key[len(folder):].partition("/")[0]
            in_order = all(a.key <= b.key for a, b in pairwise(listed))
            counted = {f.name: f for f in folders if in_order and f.name != ends_in}
            names, files = storage.list_folder(folder, LIST_LIMIT + 1)
            cut = len(names) + len(files) > LIST_LIMIT
            folders = [counted.get(name) or Folder(name) for name in names]
    # "models-old/" comes before "models/" in the storage's own order.
    folders.sort(key=lambda f: f.name.lower())
    return {"folder": folder, "folders": [asdict(f) for f in folders[:LIST_LIMIT]],
            "files": [asdict(f) for f in files[:LIST_LIMIT]],
            **({"only_first": LIST_LIMIT} if cut else {})}


def saved_from(db, name: str) -> str | None:
    """Whose files a folder in ephemeral-backup/ has: the name of the machine, or of
    the workspace. None when Manifold does not know it."""
    launch = db.get_launch(launch_of_backup(name))
    if launch and launch["lambda_instance_id"]:
        return db.machine_name(launch["lambda_instance_id"])
    return (db.get_cluster(name) or {}).get("name")


class NotAsOne(Exception):
    """Why a folder cannot be downloaded as one file."""


class Archive:
    """A folder as one .tar file, as it comes. It is not packed smaller: models
    do not get smaller, and this way its size is known before the first byte, so
    that a browser shows how far it is and notices when it broke off."""

    def __init__(self, storage: StorageClient, folder: str):
        """NotAsOne or StorageError when it cannot be had. Asks Lambda, so it is
        made in a thread."""
        self._storage = storage
        self.name = posixpath.basename(folder.rstrip("/"))
        if not self.name or not folder.endswith("/"):
            raise NotAsOne(f"{folder!r} is no folder. Its name ends with a /.")
        listed = storage.list_files(folder, LIST_LIMIT + 1)
        if len(listed) > LIST_LIMIT:
            raise NotAsOne(f"{folder} has more than {LIST_LIMIT:,} files. Download the folders in "
                           f"it one after the other.")
        files = [f for f in listed if not f.key.endswith("/")]
        if not files:
            raise NotAsOne(f"There are no files in {folder}.")
        self._heads = [(f, self._head(f, folder)) for f in files]
        self.total = sum(len(head) + _padded(f.size_bytes) for f, head in self._heads) + len(_END)
        # Whether the storage gives its files out at all is said before it begins.
        self._first: Download | None = Download(storage, files[0].key)

    def _head(self, file: StoredFile, folder: str) -> bytes:
        info = tarfile.TarInfo(f"{self.name}/{file.key[len(folder):]}")
        info.size, info.mode = file.size_bytes, 0o644
        info.mtime = int(datetime.fromisoformat(file.last_modified).timestamp())
        return info.tobuf(tarfile.PAX_FORMAT)

    async def pieces(self) -> AsyncIterator[bytes]:
        for file, head in self._heads:
            first, self._first = self._first, None
            download = first or await run_in_threadpool(Download, self._storage, file.key)
            if download.total != file.size_bytes:
                download.close()
                # Ends it in the middle, and the browser says that it failed.
                raise StorageError("refused", f"{file.key} was changed while the folder was downloaded.")
            yield head
            async for piece in download.pieces():
                yield piece
            yield bytes(_padded(file.size_bytes) - file.size_bytes)
        yield _END

    def close(self) -> None:
        if self._first:
            self._first.close()
            self._first = None


# Each file fills whole blocks, and two empty ones are the end.
_END = bytes(2 * tarfile.BLOCKSIZE)


def _padded(size: int) -> int:
    return -(-size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE


class NotDeleted(Exception):
    """Why nothing was deleted."""


class PartlyDeleted(Exception):
    """Some of the files are gone, and then one could not be deleted."""

    def __init__(self, folder: str, gone: int, of: int, why: StorageError):
        unsure = (" Whether the last ones are gone is not known: load the list again."
                  if why.kind == "silent" else "")
        super().__init__(f"{gone:,} of the {of:,} files in {folder} were deleted, and then "
                         f"it stopped: {why}{unsure}")
        self.gone, self.status = gone, why.status


def delete(storage: StorageClient, folder: str, files: int) -> dict:
    """Delete everything in `folder`. `files` is how many a person was told: with
    another number there now, a job for example writes into it, nothing is done."""
    if not folder.strip("/") or not folder.endswith("/"):
        raise NotDeleted(f"Nothing was deleted: {folder!r} is no folder. Its name ends with a /.")
    listed = storage.list_files(folder, LIST_LIMIT + 1)
    if len(listed) > LIST_LIMIT:
        raise NotDeleted(f"Nothing was deleted: {folder} has more than {LIST_LIMIT:,} files. Delete "
                         f"the folders in it one after the other, or all of it with Browse on a "
                         f"machine that has this filesystem.")
    marks = [f.key for f in listed if f.key.endswith("/")]
    keys = [f.key for f in listed if not f.key.endswith("/")]
    if len(keys) != files:
        raise NotDeleted(f"Nothing was deleted: {folder} has {len(keys):,} files now, and had {files:,} "
                         f"when it was looked at. Load the list again.")
    stop = Event()

    def remove(key: str) -> bool:
        if stop.is_set():
            return False
        try:
            storage.delete_file(key)
        except KeyError:
            pass            # somebody else was faster
        except StorageError:
            stop.set()
            raise
        return True

    with ThreadPoolExecutor(AT_ONCE) as pool:
        work = [pool.submit(remove, key) for key in keys]
    problems = [done.exception() for done in work if done.exception()]
    if problems:
        gone = sum(done.exception() is None and done.result() for done in work)
        for problem in problems:
            if not isinstance(problem, StorageError):
                raise problem
        raise PartlyDeleted(folder, gone, len(keys), problems[0])
    for key in reversed(marks):     # the inner folders first
        remove(key)
    return {"deleted": folder, "files": len(keys),
            "size_bytes": sum(f.size_bytes for f in listed)}
