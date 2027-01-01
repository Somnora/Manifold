"""What lies on a filesystem, asked of a machine that has it or of Lambda's storage.

For Autopilot and agent sessions: what is in a folder (Phase 653). They start jobs
that read files there, and guessed what a file is called. Agents over MCP have the
same as list_persistent_files.

For a job that gets a machine only for itself, before that machine is paid for: whether
the files that it needs are there (Phase 654), whether HuggingFace gives it its model
(Phase 655), and whether a training's config fits its rows (Phase 656).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.concurrency import run_in_threadpool

from . import needs_files, needs_models, storage_folders, training_config, volumes
from .connections import ConnectionState
from .hf_lookup import split_model_ref
from .hub_links import not_a_name
from .job_files import SHARED, place
from .lambda_api import FilesystemInfo
from .orchestrator import LaunchRejected, Orchestrator
from .own_models import NoKeys
from .sidecar_client import SidecarError, SidecarRefused
from .storage import LIST_LIMIT, StorageClient

logger = logging.getLogger(__name__)

LISTED = 100        # a model reads all of it, and a folder of pictures has thousands
LOOK_SECONDS = 10.0             # somebody waits, and the page gives up after 30
# Nobody says how soon Lambda's storage shows what a machine wrote. So what it does
# not show counts as missing only when no machine had the filesystem for so long.
SETTLED = timedelta(hours=1)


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
    one without a machine: NoKeys when it cannot be. `about(name)` is what Lambda says
    of one, and `ends(task)` whether a job is no server. `made_up`: the demo, where a
    job finds whatever it asks for. `model_lookup(ref, token)` asks HuggingFace, and
    `kept(id)` is where a file lies that comes with a job."""

    def __init__(self, orchestrator: Orchestrator,
                 filesystems: Callable[[], Awaitable[list[str]]],
                 storage_for: Callable[[str], Awaitable[StorageClient]], *,
                 about: Callable[[str], Awaitable[FilesystemInfo | None]] | None = None,
                 ends: Callable[[dict], bool] = lambda task: True, made_up: bool = False,
                 model_lookup: Callable[[str, str], Awaitable[dict]] | None = None,
                 token: Callable[[], str] = lambda: "",
                 kept: Callable[[str], Path | None] = lambda file_id: None):
        self._orchestrator = orchestrator
        self._filesystems = filesystems
        self._storage_for = storage_for
        self._about = about
        self._ends = ends
        self._made_up = made_up
        self._model_lookup = model_lookup
        self._token = token
        self._kept = kept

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


    # -- what a job needs -------------------------------------------------------------

    async def not_there(self, template, parameters: dict, filesystem: str,
                        brings: list[dict]) -> str | None:
        """Why this job could only fail: a file that it needs is not on its filesystem,
        or its model is not given to it. None also when nobody can tell for certain. The
        dispatcher looks again before it sends the job. `brings`: the files that come
        with the job."""
        if self._made_up:
            return None
        try:
            return await asyncio.wait_for(
                self._first_missing(template, parameters, filesystem, brings), LOOK_SECONDS)
        except Exception:       # noqa: BLE001 - nobody can tell, and the job looks itself
            logger.debug("whether %s has what the job needs is not known", filesystem,
                         exc_info=True)
            return None

    def _may_still_come(self, filesystem: str) -> bool:
        """Whether another job may write it before this one starts."""
        db = self._orchestrator.db
        for task in db.unfinished_tasks():
            machine = task["instance_id"] or task["target_instance_id"]
            writes_to = task["filesystem"] or (db.filesystem_of(machine) if machine else None)
            if writes_to in (None, filesystem) and self._ends(task):
                return True
        return False

    async def _first_missing(self, template, parameters: dict, filesystem: str,
                             brings: list[dict]) -> str | None:
        ask = None
        if not self._may_still_come(filesystem):
            machine = self._machine_with(filesystem)
            ask = (_Machine(self._orchestrator.connections[machine], filesystem) if machine
                   else await self._settled(filesystem))
        coming = {file["path"]: file for file in brings}

        def comes(path: str) -> bool:
            return any(path == b or path.startswith(f"{b}/") or b.startswith(f"{path}/")
                       for b in coming)

        async def missing(paths: list[str]) -> str | None:
            return ask and await ask.missing([path for path in paths if not comes(path)])

        async def refused(ref: str) -> str | None:
            if ask is None or self._model_lookup is None:
                return None
            why = await needs_models.why_refused(
                self._model_lookup, template, ref, self._token())
            return why if why and not await ask.has_model(
                ref, needs_models.kept_in(template)) else None

        async def read(path: str) -> str | None:
            """The beginning of a file, or None."""
            try:
                if comes(path):
                    return await run_in_threadpool(self._brought, coming.get(path))
                return await ask.text(path) if ask else None
            except Exception:       # noqa: BLE001 - the others may still be known
                logger.debug("%s was not read", path, exc_info=True)
                return None

        if why := await missing(needs_files.wanted(template, parameters)):
            return why
        for ref in needs_models.named(template, parameters):
            if why := await refused(ref):
                return why
        for config in needs_files.configs(template, parameters):
            text = await read(config)
            if why := training_config.wrong(config, text, template):
                return why
            files, model = needs_files.named_in(text or "", template)
            link = not_a_name(model)
            if why := (link and f"base_model {link}"
                       or await missing(files) or await refused(model)):
                return f"{why.rstrip('.')}. It is named in {config}."
            if why := await training_config.misfit(config, text, template, read):
                return why
        return None

    def _brought(self, file: dict | None) -> str | None:
        """The beginning of a file that comes with the job. None for one in a folder, and
        for one of an agent session before a person has said yes: it is not kept yet."""
        kept = file and not file.get("folder") and self._kept(file.get("id") or "")
        if not kept:
            return None
        with open(kept, "rb") as handle:
            return handle.read(needs_files.CONFIG_BYTES).decode("utf-8", "replace")

    async def _settled(self, filesystem: str) -> "_Storage | None":
        """Lambda's storage, when what it does not show is not there."""
        since = (datetime.now(timezone.utc) - SETTLED).isoformat(timespec="seconds")
        if self._about is None or self._orchestrator.db.had_by_a_machine_since(
                filesystem, since):
            return None
        disk = await self._about(filesystem)
        if disk is None or disk.is_in_use:      # also by a machine that is not ours
            return None
        try:
            storage = await self._storage_for(filesystem)
        except NoKeys:
            return None
        if disk.bytes_used and not await run_in_threadpool(storage.list_files, "", 1):
            return None                         # it does not show what is there
        return _Storage(storage, filesystem)


class _Machine:
    """A connected machine that has the filesystem, asked as the dispatcher does."""

    def __init__(self, conn, filesystem: str):
        self._conn, self._filesystem = conn, filesystem

    async def missing(self, paths: list[str]) -> str | None:
        """Its network disk keeps for a moment that a name was not there, so it is
        asked twice."""
        for wait in (needs_files.LOOK_AGAIN[0], None) if paths else ():
            code, said, _ = await self._conn.run(
                needs_files.look_command(paths, self._filesystem))
            if code != needs_files.NOT_THERE_EXIT:
                return None
            if wait is None:
                why = needs_files.what_is_missing(said, self._filesystem)
                return why and why.removeprefix(needs_files.DID_NOT_RUN)
            await asyncio.sleep(wait)
        return None

    async def text(self, path: str) -> str | None:
        code, text, _ = await self._conn.run(
            needs_files.read_command(path, self._filesystem) if path.endswith((".yaml", ".yml"))
            else needs_files.rows_command(path, self._filesystem, training_config.ROWS + 1))
        return text or None if code == 0 else None

    async def has_model(self, ref: str, folders: list[str]) -> bool:
        root = volumes.mount_path(self._filesystem)
        _, said, _ = await self._conn.run(needs_files.cached_command(
            split_model_ref(ref)[0], [f"{root}/{folder}" for folder in folders]))
        return bool(said.strip())


class _Storage:
    """Lambda's storage, which knows files with long names and no folders."""

    def __init__(self, storage: StorageClient, filesystem: str):
        self._storage, self._filesystem = storage, filesystem

    async def missing(self, paths: list[str]) -> str | None:
        return await run_in_threadpool(self._look, paths)

    def _look(self, paths: list[str]) -> str | None:
        """An ending may be left out, as on a machine (needs_files.look_command)."""
        for path in paths:
            if (self._storage.look(path) is None
                    and not self._storage.list_files(f"{path}/", 1)
                    and not self._storage.list_files(f"{path}.", 1)):
                folder = path.rpartition("/")[0]
                names, files = self._storage.list_folder(
                    f"{folder}/" if folder else "", needs_files.NAMES + 1)
                there = sorted([f"{name}/" for name in names]
                               + [f.key.rpartition("/")[2] for f in files])
                return needs_files.not_on(self._filesystem, path, [n for n in there if n])
        return None

    async def text(self, path: str) -> str | None:
        def read() -> str | None:
            try:
                reading = self._storage.read(path)
            except KeyError:
                return None
            try:
                return reading.read(needs_files.CONFIG_BYTES).decode("utf-8", "replace")
            finally:
                reading.close()
        return await run_in_threadpool(read)

    async def has_model(self, ref: str, folders: list[str]) -> bool:
        """True also when there is too much to look through."""
        def look() -> bool:
            for folder in folders:
                files = self._storage.list_files(f"{folder}/", LIST_LIMIT + 1)
                if len(files) > LIST_LIMIT or needs_models.among(
                        [file.key.removeprefix(f"{folder}/") for file in files], ref):
                    return True
            return False
        return await run_in_threadpool(look)


def _in_short(filesystem: str, at: str, entries: list[dict]) -> dict:
    """What nobody knows is left out, and so is what is too much to read."""
    kept = [{key: value for key, value in entry.items() if value is not None}
            for entry in entries[:LISTED]]
    more = len(entries) - len(kept)
    return {"filesystem": filesystem, "folder": at, "entries": kept,
            **({"left_out": more} if more else {})}
