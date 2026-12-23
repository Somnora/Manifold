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

import json
import posixpath
import re
import shlex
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

# The files the sidecar calls valuable, for asking a box without it. The same
# list as in sidecar/manifold_sidecar.py, which is one file of its own; a test
# compares what the two find.
VALUABLE_PATTERNS = (
    "*.safetensors", "*.pt", "*.ckpt", "*.bin", "*.gguf",
    "*.png", "*.jpg", "*.jsonl", "*.csv", "*.srt", "*.wav", "*.mp4",
)

# Runs on the box with its own Python and nothing installed. A name that is
# not UTF-8 is reported with a replacement character: it cannot be downloaded
# under that name, so it counts as not saved unless the volume gets it.
_LOOK_FOR_FILES = """
import datetime, fnmatch, json, os, stat, sys
root, patterns = sys.argv[1], sys.argv[2:]
files, unread = [], []
walk = os.walk(root, onerror=lambda e: unread.append(1)) if os.path.isdir(root) else ()
for folder, _, names in walk:
    for name in names:
        if not any(fnmatch.fnmatch(name, p) for p in patterns):
            continue
        path = os.path.join(folder, name)
        try:
            info = os.stat(path)
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            files.append({
                "path": os.fsencode(os.path.relpath(path, root)).decode("utf-8", "replace"),
                "size_bytes": info.st_size,
                "modified": datetime.datetime.fromtimestamp(
                    info.st_mtime, tz=datetime.timezone.utc).isoformat(timespec="seconds")})
files.sort(key=lambda f: f["size_bytes"], reverse=True)
print(json.dumps({"files": files, "unread": len(unread)}))
"""


def look_for_files_command(root: str = EPHEMERAL_ROOT) -> str:
    """What the sidecar's /storage/unpersisted does, as one SSH command."""
    return shlex.join(["python3", "-c", _LOOK_FOR_FILES, root, *VALUABLE_PATTERNS])


def files_found(said: str) -> tuple[list[dict], int]:
    """The answer to look_for_files_command: the files, and how many folders
    could not be read. ValueError when it is no such answer."""
    try:
        answer = json.loads(said)
        return list(answer["files"]), int(answer["unread"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an answer: {exc}") from exc


# The home folder dies with the instance too, and nothing in it is saved. What
# counts there: the files above, and the other forms results are written in. A
# file too many costs one question, a file too few costs the file.
HOME_PATTERNS = VALUABLE_PATTERNS + (
    "*.json", "*.pth", "*.npy", "*.npz", "*.parquet", "*.pkl", "*.h5")

# How many of them are named; all of them are counted.
HOME_FILES_NAMED = 20

# Not looked at: hidden names (caches, settings), installed packages, links,
# and disks mounted below the home folder (a persistent filesystem, say).
_LOOK_IN_HOME = """
import datetime, fnmatch, json, os, stat, sys
named, patterns = int(sys.argv[1]), sys.argv[2:]
home = os.path.expanduser("~")
files, unread = [], []
for folder, inner, names in os.walk(home, onerror=lambda e: unread.append(1)):
    if "pyvenv.cfg" in names or "conda-meta" in inner:
        inner[:] = []
        continue
    inner[:] = [n for n in inner if n[0] != "." and n not in ("node_modules", "site-packages")
                and not os.path.ismount(os.path.join(folder, n))]
    for name in names:
        if name[0] == "." or not any(fnmatch.fnmatch(name, p) for p in patterns):
            continue
        path = os.path.join(folder, name)
        try:
            info = os.lstat(path)
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            files.append({
                "path": "~/" + os.fsencode(os.path.relpath(path, home)).decode("utf-8", "replace"),
                "size_bytes": info.st_size,
                "modified": datetime.datetime.fromtimestamp(
                    info.st_mtime, tz=datetime.timezone.utc).isoformat(timespec="seconds")})
files.sort(key=lambda f: f["size_bytes"], reverse=True)
print(json.dumps({"count": len(files), "size_bytes": sum(f["size_bytes"] for f in files),
                  "files": files[:named], "unread": len(unread)}))
"""


def look_in_home_command() -> str:
    """What a person would miss from the login user's home folder."""
    return shlex.join(["python3", "-c", _LOOK_IN_HOME, str(HOME_FILES_NAMED), *HOME_PATTERNS])


def found_in_home(said: str) -> tuple[dict, int]:
    """The answer to look_in_home_command: {"count", "size_bytes", "files"},
    and how many folders could not be read. ValueError when it is none."""
    try:
        answer = json.loads(said)
        return ({"count": int(answer["count"]), "size_bytes": int(answer["size_bytes"]),
                 "files": list(answer["files"])}, int(answer["unread"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an answer: {exc}") from exc


def describe_home(home: dict) -> str:
    """"3 file(s), 3.8 GB, in the home folder", in the page's units (1024)."""
    size, unit = float(home["size_bytes"]), "bytes"
    for bigger in ("KB", "MB", "GB", "TB"):
        if size < 1024:
            break
        size, unit = size / 1024, bigger
    amount = f"{size:.0f}" if unit == "bytes" else f"{size:.1f}"
    return f"{home['count']} file(s), {amount} {unit}, in the home folder"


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
    if report.get("check_error"):
        parts.append(f"could not look everywhere: {report['check_error']}"
                     if report.get("files_found") is not None else
                     f"could NOT look for unsaved files: {report['check_error']}")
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
