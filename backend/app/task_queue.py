"""TaskQueue interface, backed by SQLite.

The spec requires task dispatch to live behind a single interface so
alternative backends (Redis, cloud queues) could be swapped in later
without touching callers. SQLiteTaskQueue is the only implementation today:
tasks, their state transitions, and their logs all live in the same
database as everything else, so history survives restarts for free.
"""

from __future__ import annotations

import abc
import re

from .db import Database, utcnow


# One line per layer per state during a `docker pull` in captured (non-TTY)
# output: dozens of "<hash>: Waiting / Downloading / Pull complete" lines that
# bury a job's real output and burn agent tokens on every log read. They carry
# nothing the surviving lines don't - "Pulling from ...", "Digest: ...", and
# "Status: Downloaded ..." are NOT matched here, so image identity and the
# pull's start/finish still show. The full docker output is also archived to
# the per-task log file on the instance.
_DOCKER_LAYER_NOISE = re.compile(
    r"^[0-9a-f]{12}: "
    r"(Waiting|Downloading|Verifying Checksum|Download complete|Extracting|"
    r"Pull complete|Already exists|Pulling fs layer|Preparing|"
    r"Retrying in \d+ seconds?)\b"
)


def is_docker_pull_noise(line: str) -> bool:
    """True when a captured stdout line is per-layer `docker pull` churn that
    is safe to drop from the stored job log (see the pattern above)."""
    return bool(_DOCKER_LAYER_NOISE.match(line))


def collapse_progress(line: str) -> str:
    """Render a captured stdout line the way a terminal would.

    Progress bars (pip, training loops, huggingface downloads, rsync) redraw
    one line by emitting `\\r` and overwriting from the start. When we capture
    stdout by splitting on `\\n` only, all of a bar's intermediate frames
    arrive glued into ONE line, separated by `\\r` - thousands of characters
    of "10%\\r11%\\r12%..." that a terminal never actually shows and that
    bloats the log and burns agent tokens on read. A terminal only ever
    displays the segment after the last `\\r`, so that is what we store.
    """
    line = line.rstrip("\r")
    if "\r" in line:
        line = line.rsplit("\r", 1)[-1]
    return line


class TaskQueue(abc.ABC):
    @abc.abstractmethod
    def enqueue(self, *, template: str, parameters: dict,
                auto_manage: bool = False, gpu_type: str | None = None,
                region: str | None = None,
                filesystem: str | None = None,
                target_instance_id: str | None = None,
                depends_on: list[str] | None = None,
                created_by: str | None = None,
                capsule_snapshot: dict | None = None,
                parent_capsule_id: str | None = None,
                provider: str | None = None,
                target_launch_id: str | None = None,
                for_session: str | None = None,
                exact_type: bool = False,
                stop_server: bool = False,
                files: list[dict] | None = None,
                copy_results: bool = False) -> str:
        """Add a task; returns its id.

        When auto_manage is set, the dispatcher owns the instance lifecycle
        for this job (launch -> run -> sync -> terminate) using the supplied
        gpu_type/region/filesystem.

        depends_on lists task ids this job runs AFTER: it stays queued until
        every one of them has succeeded, and settles as 'skipped' if any of
        them cannot succeed anymore. Validated by the caller (ids must exist),
        immutable after enqueue."""

    @abc.abstractmethod
    def enqueue_group(self, members: list[dict]) -> list[str]:
        """Add every member of a cluster group (Phase 118) at once, each
        with its run capsule: all of them or none. Returns the task ids in
        the order given. See Database.create_task_group for the shape."""

    @abc.abstractmethod
    def next_queued(self) -> dict | None:
        """The oldest queued task, or None."""

    @abc.abstractmethod
    def mark_running(self, task_id: str, instance_id: str) -> None: ...

    @abc.abstractmethod
    def mark_queued_again(self, task_id: str) -> None:
        """Back into the queue: it was marked running and never started."""

    @abc.abstractmethod
    def mark_finished(self, task_id: str, *, exit_code: int,
                      output_paths: list[str], error: str = "") -> None: ...

    @abc.abstractmethod
    def mark_skipped(self, task_id: str, reason: str) -> None:
        """Settle a queued task as 'skipped': it never ran and never will,
        because a task it depends on did not succeed. Distinct from 'failed'
        on purpose - failed says the job ran and broke."""

    @abc.abstractmethod
    def append_log(self, task_id: str, line: str,
                   box_line: int | None = None) -> None:
        """`box_line`: how many whole lines of the log on the box are here
        with this one, None for a line that is not from there."""

    @abc.abstractmethod
    def get_logs(self, task_id: str, tail: int | None = None,
                 after: int = -1) -> list[dict]: ...

    @abc.abstractmethod
    def get(self, task_id: str) -> dict | None: ...

    @abc.abstractmethod
    def list(self) -> list[dict]: ...

    @abc.abstractmethod
    def running_count(self) -> int: ...

    @abc.abstractmethod
    def delete(self, task_id: str) -> None: ...

    @abc.abstractmethod
    def clear_finished(self) -> int: ...


class SQLiteTaskQueue(TaskQueue):
    def __init__(self, db: Database):
        self._db = db

    def enqueue(self, *, template: str, parameters: dict,
                auto_manage: bool = False, gpu_type: str | None = None,
                region: str | None = None,
                filesystem: str | None = None,
                target_instance_id: str | None = None,
                depends_on: list[str] | None = None,
                created_by: str | None = None,
                capsule_snapshot: dict | None = None,
                parent_capsule_id: str | None = None,
                provider: str | None = None,
                target_launch_id: str | None = None,
                for_session: str | None = None,
                exact_type: bool = False,
                stop_server: bool = False,
                files: list[dict] | None = None,
                copy_results: bool = False) -> str:
        task_id = self._db.create_task(
            template=template, parameters=parameters, auto_manage=auto_manage,
            gpu_type=gpu_type, region=region, filesystem=filesystem,
            target_instance_id=target_instance_id, depends_on=depends_on,
            created_by=created_by, capsule_snapshot=capsule_snapshot,
            parent_capsule_id=parent_capsule_id, provider=provider,
            target_launch_id=target_launch_id, for_session=for_session,
            exact_type=exact_type, stop_server=stop_server, files=files,
            copy_results=copy_results)
        self._db.record_task_event(
            task_id, "queued",
            detail=f"after {', '.join(depends_on)}" if depends_on else None)
        return task_id

    def enqueue_group(self, members: list[dict]) -> list[str]:
        ids = self._db.create_task_group(members)
        for m in members:
            self._db.record_task_event(
                m["task_id"], "queued",
                detail=(f"cluster group {m['group_id']}, rank "
                        f"{m['group_rank']} ({m['group_role']})"))
        return ids

    def next_queued(self) -> dict | None:
        return self._db.next_queued_task()

    def mark_running(self, task_id: str, instance_id: str) -> None:
        self._db.update_task(
            task_id, status="running", instance_id=instance_id,
            started_at=utcnow(),
        )

    def mark_queued_again(self, task_id: str) -> None:
        self._db.update_task(task_id, status="queued", instance_id=None,
                             started_at=None)

    def mark_finished(self, task_id: str, *, exit_code: int,
                      output_paths: list[str], error: str = "") -> None:
        self._db.update_task(
            task_id,
            status="succeeded" if exit_code == 0 and not error else "failed",
            finished_at=utcnow(),
            exit_code=exit_code,
            output_paths=output_paths,
            error=error or None,
        )
        self._db.finalize_run_capsule(task_id)

    def mark_skipped(self, task_id: str, reason: str) -> None:
        self._db.update_task(
            task_id,
            status="skipped",
            finished_at=utcnow(),
            error=reason,
        )
        self._db.finalize_run_capsule(task_id)

    def append_log(self, task_id: str, line: str,
                   box_line: int | None = None) -> None:
        line = collapse_progress(line)
        if is_docker_pull_noise(line):
            return   # per-layer pull churn: dropped, never stored
        self._db.append_task_log(task_id, line, box_line)

    def get_logs(self, task_id: str, tail: int | None = None,
                 after: int = -1) -> list[dict]:
        return self._db.get_task_logs(task_id, tail, after)

    def get(self, task_id: str) -> dict | None:
        return self._db.get_task(task_id)

    def list(self) -> list[dict]:
        return self._db.list_tasks()

    def running_count(self) -> int:
        return self._db.running_task_count()

    def delete(self, task_id: str) -> None:
        self._db.delete_task(task_id)

    def clear_finished(self) -> int:
        return self._db.delete_finished_tasks()
