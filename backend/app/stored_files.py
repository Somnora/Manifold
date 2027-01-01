"""What lies in a folder of a filesystem, for Autopilot and agent sessions (Phase 653).

They start jobs that read files there. Before, nothing told them what the files are
called: a run with the goal "train on my data" guessed a name, and the job failed.
Agents over MCP have the same as list_persistent_files.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi.concurrency import run_in_threadpool

from . import storage_folders, volumes
from .connections import ConnectionState
from .job_files import SHARED, place
from .orchestrator import LaunchRejected, Orchestrator
from .own_models import NoKeys
from .sidecar_client import SidecarError, SidecarRefused
from .storage import StorageClient

LISTED = 100        # a model reads all of it, and a folder of pictures has thousands


class CannotLook(Exception):
    """Why nobody can say what is there. For the model that asked."""


def below(filesystem: str, folder: str) -> str:
    """`folder` from the root of the filesystem; "" is the root itself. A model also
    writes it as a machine has it (/lambda/nfs/<name>/outputs) or as most jobs do
    (/data/outputs)."""
    path, mount = folder.strip(), volumes.mount_path(filesystem)
    if path == mount or path.startswith(f"{mount}/"):
        path = path[len(mount):]
    elif path.startswith("/data/") and path.split("/")[2] in SHARED:
        path = path.removeprefix("/data/")
    path = path.strip("/")
    if path in ("", "."):
        return ""
    try:
        return place(path)
    except ValueError as exc:
        raise CannotLook(f"folder {folder!r} cannot be looked at: {exc}") from None


class StoredFiles:
    """`filesystems` answers the names of Lambda's, and `storage_for(name)` how to read
    one without a machine: NoKeys when it cannot be."""

    def __init__(self, orchestrator: Orchestrator,
                 filesystems: Callable[[], Awaitable[list[str]]],
                 storage_for: Callable[[str], Awaitable[StorageClient]]):
        self._orchestrator = orchestrator
        self._filesystems = filesystems
        self._storage_for = storage_for

    async def list(self, filesystem: str, folder: str = "") -> dict:
        """One level: {filesystem, folder, entries, left_out?}. CannotLook when a
        machine and the storage have no answer; StorageError and LambdaAPIError as
        Lambda says them."""
        at = below(filesystem, folder)
        silent = ""
        if machine := self._machine_with(filesystem):
            try:
                return _in_short(filesystem, at, await self._there(machine, filesystem, at))
            except SidecarRefused as exc:
                said = str(exc).removeprefix("persistent:").removeprefix(f"{filesystem}/")
                raise CannotLook(f"on {filesystem}: {said}") from exc
            except (SidecarError, LaunchRejected) as exc:       # the storage may know
                why = exc.detail if isinstance(exc, LaunchRejected) else exc
                silent = f"{self._orchestrator.db.machine_name(machine)} has it and gave no " \
                         f"answer ({why}). "
        return _in_short(filesystem, at, await self._in_storage(filesystem, at, silent))

    def _machine_with(self, filesystem: str) -> str | None:
        for iid, conn in self._orchestrator.connections.items():
            if (conn.state is ConnectionState.CONNECTED
                    and self._orchestrator.db.filesystem_of(iid) == filesystem):
                return iid
        return None

    async def _there(self, machine: str, filesystem: str, at: str) -> list[dict]:
        await self._orchestrator.assert_mounted_path(
            machine, volumes.mount_path(filesystem), refusal="Nothing was listed.")
        sidecar = self._orchestrator.sidecar_for(machine)
        if sidecar is None:
            raise SidecarError("its connection just went")
        listed = await sidecar.list_dir("persistent", f"{filesystem}/{at}".rstrip("/"))
        return listed["entries"]

    async def _in_storage(self, filesystem: str, at: str, silent: str) -> list[dict]:
        google = [v["name"] for v in self._orchestrator.db.list_volumes()]
        if filesystem in google:
            raise CannotLook(f"{silent}{filesystem} is a volume at Google Cloud: its files can "
                             f"be seen only while a connected machine has it.")
        names = await self._filesystems()
        if filesystem not in names:
            raise CannotLook(f"{silent}There is no filesystem {filesystem!r}. There are: "
                             f"{', '.join(sorted(names + google)) or 'none'}.")
        try:
            storage = await self._storage_for(filesystem)
        except NoKeys:
            raise CannotLook(
                f"{silent}The files on {filesystem} can be seen while a connected machine has "
                f"it, or with Lambda's S3 keys, which the user saves under Settings, S3 storage "
                f"keys. Ask the user for the name of a file that you need.") from None
        seen = await run_in_threadpool(storage_folders.look_in, storage, at and f"{at}/")
        entries = [{"name": f["name"], "is_dir": True, "files": f["files"],
                    "size_bytes": f["size_bytes"], "modified": f["last_modified"]}
                   for f in seen["folders"]]
        entries += [{"name": f["key"].rpartition("/")[2], "is_dir": False,
                     "size_bytes": f["size_bytes"], "modified": f["last_modified"]}
                    for f in seen["files"]]
        if at and not entries:      # the storage has no folders, only long names
            raise CannotLook(f"on {filesystem}: no file's name begins with {at}/, so there is "
                             f"no such folder, or it is empty")
        return entries


def _in_short(filesystem: str, at: str, entries: list[dict]) -> dict:
    """What nobody knows is left out, and so is what is too much to read."""
    kept = [{key: value for key, value in entry.items() if value is not None}
            for entry in entries[:LISTED]]
    more = len(entries) - len(kept)
    return {"filesystem": filesystem, "folder": at, "entries": kept,
            **({"left_out": more} if more else {})}
