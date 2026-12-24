"""When is a disk on a GPU machine nearly full, and how is it said (Phase 173)?

A job that cannot write fails, often after hours, when it saves a checkpoint.
Pure decisions. The machine is asked by the dispatcher (_look_at_the_disks).
"""

from __future__ import annotations

GB = 2 ** 30            # as the dashboard counts
NEARLY_FULL_PART = 0.05
# On a disk of 100 to 200 GB one twentieth is less than one large checkpoint.
NEARLY_FULL_BYTES = 10 * GB
LARGE_DISK_BYTES = 100 * GB


def is_nearly_full(disk: dict) -> bool:
    total, free = disk["total_bytes"], disk["free_bytes"]
    enough = total * NEARLY_FULL_PART
    if total >= LARGE_DISK_BYTES:
        enough = max(enough, NEARLY_FULL_BYTES)
    return free < enough


def in_words(disk: dict) -> str:
    return (f"{disk['free_bytes'] / GB:.1f} GB of {disk['total_bytes'] / GB:.0f} GB "
            f"are free on the disk of {disk['path']}")
