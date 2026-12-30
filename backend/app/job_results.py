"""What a job wrote comes to this computer when it has succeeded (Phase 492).

Results are on the job's filesystem, and only a running machine reaches that.
A machine that was launched for one job is ended right after it, so this is the
last thing that it does.

Which files are results nobody has to say: those that changed since the job
began, in the places that it writes to (its `output_paths`). The smallest come
first. A limit for their size and one for the time bound what the machine costs
meanwhile; what they leave out stays on the filesystem and is named.

A job's row says how it went (`results`): "wanted", "copying", and then "here",
"partly", "none" or "failed".
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shlex
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import TaskSettings
from .connections import link_is_gone
from .data_safety import as_root, local_path, readable
from .disk import disk_is_full
from .orchestrator import forget_arriving

logger = logging.getLogger(__name__)

GOES_ON = ("wanted", "copying")
MOST_FILES = 2000
NAMED = 10                      # so many of the files that stayed there
TRY_AGAIN_SECONDS = 5.0
SAYS_SECONDS = 2.0              # how often the row says how far it is
CLOCKS_DIFFER_SECONDS = 5       # the filesystem's and the machine's
CLOCK = "python3 -c 'import time; print(time.time())'"

# Runs on the instance. What is not a result: what Manifold itself keeps on a
# filesystem, downloaded models, what came with the job, and an earlier result
# that was moved aside. A link is left out; what it leads to is found in its own
# place. The time of the last change and not of the content: `wget` and `tar` give
# a file the one that it had elsewhere.
_LOOK = """
import json, os, re, stat, sys
asked = json.loads(sys.argv[1])
root, came, after = asked["root"], set(asked["came"]), asked["after"]
found, unread = {}, []

def ours(path):
    first = path.split("/")[0]
    return (first in ("cache", "task-logs", "ephemeral-backup") or path in came
            or "/.manifold" in "/" + path or path.endswith("__pycache__")
            or re.search("-before-[0-9]{8}-[0-9]{6}", path))

for place in asked["places"]:
    for folder, names, files in os.walk(place, onerror=lambda e: unread.append(e.filename)):
        inside = lambda name: os.path.relpath(os.path.join(folder, name), root)
        names[:] = [name for name in names if not ours(inside(name))]
        for name in files:
            path = inside(name)
            try:
                about = os.lstat(os.path.join(folder, name))
            except FileNotFoundError:       # deleted meanwhile
                continue
            except OSError:
                unread.append(path)
                continue
            if stat.S_ISREG(about.st_mode) and about.st_ctime >= after and not ours(path):
                found[path] = about.st_size
some = sorted(found.items(), key=lambda one: one[1])
print(json.dumps({"files": some[:asked["most"]], "count": len(some),
                  "bytes": sum(found.values()), "unread": len(unread)}))
"""


class OutOfTime(Exception):
    """The time that the copy may take is over."""


def look_command(filesystem: str, places: list[str], after: float,
                 came: list[str], most: int = MOST_FILES) -> str:
    """Shell that lists what changed in `places` after that time of the machine."""
    return shlex.join(["python3", "-c", _LOOK, json.dumps({
        "root": f"/lambda/nfs/{filesystem}", "places": places,
        "after": after, "came": came, "most": most})])


def asked_of(command: str) -> dict | None:
    """What a look_command asks, for the demo's machine, which has no Python."""
    words = shlex.split(command) if command.startswith("python3 -c") else []
    return json.loads(words[3]) if len(words) == 4 and words[2] == _LOOK else None


def what_fits(files: list[tuple[str, int]], max_bytes: float
              ) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """(those to copy, those that are too much). `files` are sorted by size."""
    used, take = 0, 0
    for _path, size in files:
        used += size
        if used > max_bytes:
            break
        take += 1
    return files[:take], files[take:]


class JobResults:
    """Copies them, for each job that asked for it when it was queued."""

    def __init__(self, db, settings: TaskSettings, orchestrator, *,
                 touch: Callable[[str], None], notifier=None,
                 clock: Callable[[], float] = time.monotonic):
        self.db = db
        self.settings = settings
        self.orchestrator = orchestrator
        self._touch = touch
        self._notifier = notifier
        self._clock = clock
        self._going: dict[str, asyncio.Task] = {}
        self._since: dict[str, float] = {}      # when each was first seen

    @property
    def _limit(self) -> float:
        return self.settings.results_max_minutes * 60

    def goes_on(self, task: dict) -> bool:
        """Whether its machine is still needed for this. Never for much longer
        than the copy may take: a machine must not cost money for a mistake
        in here."""
        if (task.get("results") or {}).get("state") not in GOES_ON:
            return False
        since = self._since.setdefault(task["id"], self._clock())
        return self._clock() - since < self._limit + 60

    def look(self) -> None:
        """Begin with every job that ended and has not had its results copied,
        also one from before Manifold was closed."""
        for task in self.db.tasks_with_results_to_copy():
            if task["status"] != "succeeded":
                self._settle(task, {"state": "none", "error":
                                    "the job did not succeed, so nothing was copied"})
            elif task["id"] not in self._going:
                self._since.setdefault(task["id"], self._clock())
                copy = self._going[task["id"]] = asyncio.create_task(self._bring(task))
                copy.add_done_callback(
                    lambda _copy, task_id=task["id"]: self._going.pop(task_id, None))

    async def stop(self) -> None:
        """What has arrived stays, and the next start goes on from it."""
        for copy in list(self._going.values()):
            while not copy.done():      # the first one makes it close its file,
                copy.cancel()           # for which it asks the machine
                await asyncio.wait({copy}, timeout=0.1)

    def _settle(self, task: dict, results: dict) -> None:
        self.db.update_task(task["id"], results=results)
        self._since.pop(task["id"], None)

    async def _bring(self, task: dict) -> None:
        results: dict = {"state": "copying", "files": 0, "bytes": 0}
        try:
            async with asyncio.timeout(self._limit + 30):   # a read that never ends
                await self._until_it_is_here(task, results)
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            results["error"] = "the machine stopped answering while they were copied"
        except OutOfTime:
            pass                        # `left` says it
        except Exception as exc:        # noqa: BLE001 - the machine waits for an end
            logger.warning("the results of job %s: %s", task["id"], readable(str(exc)))
            results["error"] = readable(str(exc)) or type(exc).__name__
        for name in ("of_files", "of_bytes"):
            results.pop(name, None)
        if (folder := results.get("folder")):
            with contextlib.suppress(OSError):
                forget_arriving(Path(folder))
            if not results["files"]:
                del results["folder"]
        results["state"] = (
            "partly" if results["files"] and (results.get("left") or results.get("error"))
            else "here" if results["files"]
            else "failed" if results.get("left") or results.get("error") else "none")
        self._settle(task, results)
        self._say(task, results)

    async def _until_it_is_here(self, task: dict, results: dict) -> None:
        """A line that breaks is waited for as long as there is time."""
        while True:
            try:
                return await self._copy(task, results)
            except Exception as exc:
                if not link_is_gone(exc):
                    raise
                launch = self.db.find_launch_by_instance(task["instance_id"]) or {}
                if launch.get("status") == "terminated":
                    raise ConnectionError(
                        "its machine was ended before everything was copied") from exc
                if self._time_is_over(task):
                    raise
            await asyncio.sleep(TRY_AGAIN_SECONDS)

    def _time_is_over(self, task: dict) -> bool:
        return self._clock() - self._since[task["id"]] >= self._limit

    async def _copy(self, task: dict, results: dict) -> None:
        instance_id = task["instance_id"]
        conn = self.orchestrator.connections.get(instance_id)
        if conn is None:
            raise ConnectionError(f"there is no connection to "
                                  f"{self.db.machine_name(instance_id)}")
        filesystem = self.db.filesystem_of(instance_id)
        if not filesystem or not task["output_paths"]:
            return
        root = f"/lambda/nfs/{filesystem}"
        found = await self._look(conn, task, filesystem)
        take, too_much = what_fits([(path, size) for path, size in found["files"]],
                                   self.settings.results_max_gb * 1e9)
        day = datetime.fromisoformat(task["finished_at"]).astimezone().strftime("%Y-%m-%d")
        name = f"{day}-{task['template']}-{task['id'][:8]}"
        results.update(files=0, bytes=0, of_files=len(take),
                       of_bytes=sum(size for _path, size in take))
        if take:
            results["folder"] = str(Path(self.settings.results_dir).expanduser() / name)
        said = 0.0

        def on_chunk(sent: int) -> None:
            nonlocal said
            if self._time_is_over(task):
                raise OutOfTime
            if self._clock() - said >= SAYS_SECONDS:
                said = self._clock()
                self._touch(instance_id)
                self.db.update_task(task["id"], results={
                    **results, "bytes": results["bytes"] + sent})

        left = [*too_much]
        why = (f"together they are more than {self.settings.results_max_gb:g} GB"
               if too_much else "")
        for at, (path, size) in enumerate(take):
            try:
                on_chunk(0)
                written = await self.orchestrator.copy_here(
                    conn, f"{root}/{path}", local_path(self.settings.results_dir, name, path),
                    on_chunk)
            except OutOfTime:
                left = take[at:] + left
                why = (f"the time for it was over after "
                       f"{self.settings.results_max_minutes:g} minutes")
                break
            except FileNotFoundError:   # deleted meanwhile, so it is no result
                continue
            except Exception as exc:    # noqa: BLE001 - the others are copied
                if link_is_gone(exc):
                    raise
                left.insert(0, (path, size))
                why = readable(str(exc))
                if disk_is_full(exc):
                    left = take[at:] + left[1:]
                    break
                continue
            results["files"] += 1
            results["bytes"] += written
        not_listed = found["count"] - len(found["files"])
        if left or not_listed:
            results["left"] = {
                "files": len(left) + not_listed,
                "bytes": (sum(size for _path, size in left) + found["bytes"]
                          - sum(size for _path, size in found["files"])),
                "why": why or f"there are more than {MOST_FILES} files",
                "named": [readable(path) for path, _size in left[:NAMED]]}

    async def _look(self, conn, task: dict, filesystem: str) -> dict:
        # When the job began, by the clock of the machine. Its answer is old by
        # the time that it is here, which can only make this too early.
        code, out, err = await conn.run(CLOCK, timeout=60.0)
        if code != 0:
            raise RuntimeError(f"the machine did not say what time it is: "
                               f"{err.strip()[-200:] or f'exit {code}'}")
        ran = datetime.now(timezone.utc) - datetime.fromisoformat(task["started_at"])
        command = look_command(
            filesystem, task["output_paths"],
            float(out) - ran.total_seconds() - CLOCKS_DIFFER_SECONDS,
            [file["path"] for file in task.get("files") or []])
        code, out, err = await conn.run(command, timeout=120.0)
        if code == 0 and json.loads(out)["unread"]:
            # A container made a folder that is for root alone.
            again = await conn.run(as_root(command), timeout=120.0)
            if again[0] == 0:
                code, out, err = again
        if code != 0:
            raise RuntimeError(f"the machine could not say what the job wrote: "
                               f"{err.strip()[-200:] or f'exit {code}'}")
        return json.loads(out)

    def _say(self, task: dict, results: dict) -> None:
        detail = summary(results)
        self.db.record_audit("backend", "job_results", f"job {task['id']}: {detail}")
        if self._notifier is not None and results["state"] != "none":
            of = f"results of {task['template']}"
            self._notifier.notify("data_transferred", {
                "here": f"The {of} are on this computer",
                "partly": f"Some {of} are on this computer",
                "failed": f"The {of} could not be copied to this computer",
            }[results["state"]], detail, ref=task["id"])


def summary(results: dict) -> str:
    """How it went, in one sentence or two."""
    said = []
    if results.get("files"):
        said.append(f"{results['files']} file{'s' * (results['files'] != 1)} "
                    f"({results['bytes'] / 1e6:.1f} MB) copied to {results['folder']}")
    if left := results.get("left"):
        said.append(f"{left['files']} ({left['bytes'] / 1e6:.1f} MB) stayed on the "
                    f"filesystem: {left['why']}")
    if results.get("error"):
        said.append(results["error"])
    return ". ".join(said) or "it changed no files on its filesystem"
