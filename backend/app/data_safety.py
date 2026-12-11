"""Data safety: deciding what to save off an instance before it dies.

An instance's scratch disk (/workspace/ephemeral) is destroyed with the
instance. The persistent filesystem (/lambda/nfs/<name>) survives. The
sidecar reports which ephemeral files look valuable — model weights,
datasets, images, transcripts — and Manifold has always REFUSED to terminate
while any exist (the Phase 3 safety hook).

Refusing is the right answer when a human is watching. It is the wrong answer
at 3am: an autopilot run hits the block, the GPU keeps billing, and nobody
sees the error. So termination now RESCUES first and re-checks after.

This module is the pure half: given a file list and a policy, decide what to
save, where, and what will not fit. It does no I/O — the transport (rsync to
the persistent volume, SFTP down to this machine) lives in the orchestrator,
which owns the connections. Keeping the decisions here means they can be
tested without an instance, an SSH server, or a byte of network.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path

# Where the sidecar's relative paths are rooted on the instance. Mirrors the
# sidecar's EPHEMERAL_ROOT; both would have to change together.
EPHEMERAL_ROOT = "/workspace/ephemeral"

# The "deliverable" convention: templates write what a job PRODUCED under
# outputs/. Checkpoints, caches, and intermediate scratch live elsewhere, so
# scope="outputs" is the cheap rescue (pull the results, leave the weights).
OUTPUTS_PREFIX = "outputs/"

GIB = 1024 ** 3


@dataclass
class RescuePlan:
    """What a rescue will do, decided before a single byte moves."""
    # Files to pull down to this machine, in the order they will be fetched.
    download: list[dict] = field(default_factory=list)
    # Files deliberately NOT downloaded, each with a reason. These are only
    # a data-loss risk if they are not ALSO going to the persistent volume —
    # the caller weighs that; this module just reports honestly.
    skipped: list[dict] = field(default_factory=list)
    total_download_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "download": self.download,
            "skipped": self.skipped,
            "total_download_bytes": self.total_download_bytes,
        }


def in_scope(file: dict, scope: str) -> bool:
    """Does this unpersisted file fall inside the rescue scope?

    "all"     everything the sidecar flagged as valuable.
    "outputs" only a job's deliverables (outputs/...), so a 40 GB checkpoint
              does not get dragged over a home internet connection just
              because a run finished.
    """
    if scope != "outputs":
        return True
    path = str(file.get("path", "")).lstrip("/")
    return path.startswith(OUTPUTS_PREFIX)


def plan_local_transfer(files: list[dict], *, scope: str,
                        max_bytes: int) -> RescuePlan:
    """Decide which files to pull to this machine, within a byte budget.

    Smallest first: with a limited budget, saving nine small datasets beats
    saving one checkpoint that eats the whole allowance. Anything that does
    not fit is skipped WITH A REASON and surfaced to the user — a rescue that
    quietly drops files is worse than no rescue, because it lies.
    """
    plan = RescuePlan()
    candidates = []
    for f in files:
        if not in_scope(f, scope):
            plan.skipped.append({
                **f, "reason": f"outside the '{scope}' rescue scope"})
            continue
        candidates.append(f)

    used = 0
    for f in sorted(candidates, key=lambda f: int(f.get("size_bytes", 0) or 0)):
        size = int(f.get("size_bytes", 0) or 0)
        if used + size > max_bytes:
            plan.skipped.append({
                **f,
                "reason": (
                    f"over the {max_bytes / GIB:.0f} GiB local transfer "
                    f"budget (this file is {size / GIB:.1f} GiB)"
                ),
            })
            continue
        used += size
        plan.download.append(f)
    plan.total_download_bytes = used
    return plan


# The only place on scratch a template may declare a re-downloadable cache.
# Mirrors templates.CACHE_PREFIX ("{persistent}/cache/"), which is the only
# mount the loader lets fall back to scratch.
CACHE_ROOT = EPHEMERAL_ROOT + "/cache"


def split_declared_cache(files: list[dict], cache_dirs: list[str]
                         ) -> tuple[list[dict], list[dict]]:
    """(files to rescue, files inside a declared cache).

    `cache_dirs` are absolute directories on the instance that a template
    DECLARED a re-downloadable cache and that landed on scratch because the
    box has no filesystem (a serve template's HuggingFace cache: the mount
    marked fallback_ephemeral). The sidecar flags the weights in there as
    valuable, which they are not: a cache is the one thing on scratch that
    is rebuilt by running the job again. Counting them as unsaved made
    every scratch serving box unreapable - nothing could save 40 GB of
    weights with no filesystem to sync to, so the idle sweep was refused
    forever and the GPU billed until a human noticed.

    Deliberately narrow, because the other side of this split is deleted
    with the instance:
    - only a directory strictly inside /workspace/ephemeral/cache counts.
      Anything else passed in is ignored, so a wrong caller cannot widen
      the exemption to outputs/ or to scratch as a whole;
    - a file is matched by its own confined path, on whole path
      components (cache/hf-old is not inside cache/hf);
    - a path that does not confine under scratch is never a cache file.
    Everything not provably inside a declared cache stays in the rescue.
    """
    roots = []
    for d in cache_dirs:
        root = posixpath.normpath(str(d))
        if root.startswith(CACHE_ROOT + "/"):
            roots.append(root)
    if not roots:
        return list(files), []
    keep, cache = [], []
    for f in files:
        try:
            path = remote_path(str(f.get("path", "")))
        except ValueError:
            keep.append(f)
            continue
        if any(path.startswith(root + "/") for root in roots):
            cache.append(f)
        else:
            keep.append(f)
    return keep, cache


def remote_path(rel_path: str) -> str:
    """Absolute path on the instance for a sidecar-reported file.

    The sidecar reports paths relative to its ephemeral root; a hostile or
    buggy one must not be able to make us read /etc/shadow, so the result is
    normalized and confined back under the root.
    """
    joined = posixpath.normpath(posixpath.join(EPHEMERAL_ROOT, rel_path))
    if joined != EPHEMERAL_ROOT and not joined.startswith(EPHEMERAL_ROOT + "/"):
        raise ValueError(f"path escapes {EPHEMERAL_ROOT}: {rel_path!r}")
    return joined


def local_path(local_dir: str, instance_id: str, rel_path: str) -> Path:
    """Where a rescued file lands on THIS machine.

    <local_dir>/<instance_id>/<the file's path on the instance>, so two
    instances rescuing the same filename never collide and the layout still
    reads like the box it came from. Same confinement rule as above: a path
    from the instance can never write outside the rescue directory.
    """
    root = Path(local_dir).expanduser().resolve() / instance_id
    target = (root / rel_path.lstrip("/")).resolve()
    if not str(target).startswith(str(root) + "/") and target != root:
        raise ValueError(f"path escapes the rescue directory: {rel_path!r}")
    return target


# Where the rescue rsyncs scratch on the persistent filesystem. Under the
# filesystem's mount point; the single-instance path is exactly this, as
# it has always been.
BACKUP_DIR = "ephemeral-backup"

# A cluster id or rank that goes into a shell command line. Cluster ids
# are uuid hex; anything else is refused rather than quoted.
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def backup_destination(filesystem: str, *, cluster_id: str | None = None,
                       node_rank: int | None = None) -> str:
    """The directory a rescue copies scratch into (Phase 118).

    A single instance: /lambda/nfs/<fs>/ephemeral-backup/, byte for byte
    what it always was. A cluster node:
    /lambda/nfs/<fs>/ephemeral-backup/<cluster_id>/n<rank>/.

    Why the cluster path differs: the nodes of a cluster share one
    filesystem, and the rescue copies each node's WHOLE scratch dir.
    Into one shared folder, two nodes holding outputs/model.pt would
    overwrite each other while both rescues reported success, and the
    terminate that followed would destroy the copy that lost. One folder
    per node keeps every node's files.

    Raises ValueError for a cluster id or rank that is not plain (the path
    goes into a shell command); the rescue reports that as a failed sync,
    which leaves the files counted as unsaved.
    """
    base = f"/lambda/nfs/{filesystem}/{BACKUP_DIR}/"
    if cluster_id is None and node_rank is None:
        return base
    if (cluster_id is None or node_rank is None
            or not _SAFE_COMPONENT.match(str(cluster_id))
            or isinstance(node_rank, bool) or not isinstance(node_rank, int)
            or node_rank < 0):
        raise ValueError(
            f"cannot build a per-node backup path from cluster "
            f"{cluster_id!r} and rank {node_rank!r}")
    return f"{base}{cluster_id}/n{node_rank}/"


def summarize(report: dict) -> str:
    """One human line for the audit log and the notification body."""
    saved = len(report.get("downloaded", []))
    synced = report.get("synced_to")
    left = len(report.get("unsaved", []))
    parts = []
    if synced:
        parts.append(f"synced scratch to {synced}")
    if saved:
        got = report.get("downloaded_bytes", 0)
        parts.append(f"downloaded {saved} file(s), {got / GIB:.2f} GiB")
    if left:
        parts.append(f"{left} file(s) could NOT be saved")
    cache = len(report.get("cache_not_saved", []))
    if cache and not synced:
        # Said every time, so the record never reads as "nothing was
        # there": files were there, and they were left on purpose.
        parts.append(f"{cache} model-cache file(s) left behind "
                     f"(re-downloadable, declared a cache by their template)")
    return "; ".join(parts) or "nothing to rescue"
