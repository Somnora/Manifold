"""Data safety: deciding what to save off an instance before it dies.

An instance's scratch disk (/workspace/ephemeral) is destroyed with the
instance. The persistent filesystem (/lambda/nfs/<name>) survives. A
look over SSH says which ephemeral files look valuable — model weights,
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

import hashlib
import json
import os
import posixpath
import re
import shlex
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote

from .counted import counted

# Where the relative paths are rooted on the instance. The same folder as in
# sidecar/manifold_sidecar.py; both would have to change together.
EPHEMERAL_ROOT = "/workspace/ephemeral"

# The "deliverable" convention: templates write what a job PRODUCED under
# outputs/. Checkpoints, caches, and intermediate scratch live elsewhere, so
# scope="outputs" is the cheap rescue (pull the results, leave the weights).
OUTPUTS_PREFIX = "outputs/"

GIB = 1024 ** 3

# File types that are somebody's results. While one of these on the scratch disk
# cannot be saved, no termination goes through.
VALUABLE_PATTERNS = (
    "*.safetensors", "*.pt", "*.pth", "*.ckpt", "*.bin", "*.gguf",
    "*.npy", "*.npz", "*.parquet", "*.pkl", "*.h5",
    "*.png", "*.jpg", "*.jsonl", "*.csv", "*.srt", "*.wav", "*.mp4",
)

# The home folder dies with the instance too, and nothing in it is saved. What
# is asked about there. On the scratch disk JSON is one of the other files: it
# is saved when it can be, and stops nothing.
HOME_PATTERNS = VALUABLE_PATTERNS + ("*.json",)

# How many files of the home folder are named; all of them are counted.
HOME_FILES_NAMED = 20

# The next three run on the box with its own Python and nothing installed.
#
# _WALK finds the files that die with the machine, for the look and for the
# copy, so that both mean the same ones.
# - Installed packages are left out, and hidden names and the scratch disk's
#   cache folder unless a pattern asks for them.
# - In the home folder all hidden names, links and mounted disks (a persistent
#   filesystem, say) are left out.
# - A link on the scratch disk may lead to a file or folder elsewhere on the
#   machine. rsync copies the link alone, so what it leads to is walked here.
#   Not when it stays (a persistent filesystem, a network disk), and no folder
#   of the system. Each folder once: links can lead in circles.
# - What may not be read goes to `unread`. A container writes as root, and
#   safetensors gives a model file to its owner alone, so this is common; the
#   caller then runs the same command again with as_root.
_WALK = """
import datetime, fnmatch, functools, json, os, stat, subprocess, sys, time

SYSTEM = "bin boot dev etc lib lib32 lib64 libx32 proc run sbin snap sys usr var".split()
if os.path.expanduser("~") != "/root":      # as sudo too: a container's links lead there
    SYSTEM.append("root")
NETWORK = "nfs nfs4 cifs smb3 lustre ceph fuse.sshfs fuse.s3fs fuse.gcsfuse fuse.rclone".split()
try:
    with open("/proc/mounts", errors="replace") as table:
        DISKS = dict(line.split()[1:3] for line in table)
except OSError:
    DISKS = {}

@functools.lru_cache(None)
def stays(folder):
    while not os.path.ismount(folder):
        folder = os.path.dirname(folder)
    return folder.startswith("/lambda/nfs/") or DISKS.get(folder) in NETWORK

def of_the_system(place):
    return (place.split("/")[1] in ["", *SYSTEM]
            and not place.startswith(("/dev/shm/", "/var/tmp/")))

def walk(root, home, patterns, unread):
    # Yields each file's name below root, its stat, whether a pattern asks for
    # it, and the link on the scratch disk that it is behind, or "".
    def closed(exc):        # top and shown are the loop's
        if not isinstance(exc, FileNotFoundError):      # it went away just now
            unread.append(os.path.normpath(os.path.join(
                shown, os.path.relpath(exc.filename, top))) + "/")

    disk = os.path.realpath(root)
    places, seen = [(root, "", "")] if os.path.isdir(root) else [], {disk}
    for top, shown, behind in places:           # which grows meanwhile
        away = home or behind
        for folder, inner, names in os.walk(top, onerror=closed):
            below = os.path.normpath(os.path.join(shown, os.path.relpath(folder, top)))
            skip = {"node_modules", "site-packages"}
            if "conda-meta" in inner:
                skip.update(inner)
            if "pyvenv.cfg" in names:
                skip.update(("bin", "etc", "include", "lib", "lib64", "share"))
            inner[:] = [n for n in inner if n not in skip and not (away and n[0] == ".")]
            for name in list(inner):
                path = os.path.join(folder, name)
                if away and (path == disk or os.path.ismount(path) and (home or stays(path))):
                    inner.remove(name)
                elif not home and os.path.islink(path):
                    target = os.path.realpath(path)
                    inside = os.path.normpath(os.path.join(below, name))
                    parts = inside.split(os.sep)
                    if not (target in seen or target.startswith(disk + os.sep)
                            or parts[0] == "cache" or any(p[0] == "." for p in parts)
                            or of_the_system(target) or stays(target)):
                        seen.add(target)
                        places.append((target, inside, behind or inside))
            for name in names:
                path = os.path.join(folder, name)
                inside = os.path.normpath(os.path.join(below, name))
                parts = inside.split(os.sep)
                hidden = any(p[0] == "." for p in parts)
                wanted = (any(fnmatch.fnmatch(name, p) for p in patterns)
                          and not (away and hidden))
                if not wanted and (hidden or parts[0] == "cache"):
                    continue
                link = behind
                try:
                    info = os.lstat(path)
                    if stat.S_ISLNK(info.st_mode) and not home:
                        target = os.path.realpath(path)
                        if target.startswith(disk + os.sep):
                            if not wanted:
                                continue
                        elif stays(os.path.dirname(target)) or of_the_system(target) and not wanted:
                            continue
                        else:
                            link = behind or inside
                        info = os.stat(path)
                except OSError as exc:
                    if isinstance(exc, PermissionError):    # what a link leads to
                        unread.append(inside)
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield inside, info, wanted, link
"""

# What is there. `files` are those that match a pattern, `others` counts the
# rest of what somebody put there and names the newest five, without the job
# logs, which Manifold has itself. A file that changed in the last seconds is
# `fresh`: somebody may be writing it. A byte of a name that is not UTF-8 comes as
# one half of a surrogate pair, which JSON can carry (see what_was_found).
_LOOK = _WALK + """
place, named, patterns = sys.argv[1], int(sys.argv[2]), sys.argv[4:]
fresh_since = time.time() - float(sys.argv[3])
home, root = place == "~", os.path.expanduser(place)

def name_of(inside):
    return os.fsencode(inside).decode("utf-8", "surrogateescape")

files, others, unread, newest = [], [0, 0], [], []
for inside, info, wanted, link in walk(root, home, patterns, unread):
    if wanted:
        files.append({
            "path": "~/" * home + name_of(inside),
            "size_bytes": info.st_size,
            "modified": datetime.datetime.fromtimestamp(
                info.st_mtime, tz=datetime.timezone.utc).isoformat(timespec="milliseconds"),
            **({"fresh": True} if info.st_mtime > fresh_since else {})})
    else:
        others[0] += 1
        others[1] += info.st_size
        if not inside.startswith("task-logs/"):
            newest.append((info.st_mtime, "~/" * home + name_of(inside)))
            if len(newest) > 1000:
                newest = sorted(newest)[-5:]
files.sort(key=lambda f: f["size_bytes"], reverse=True)
print(json.dumps({"count": len(files), "size_bytes": sum(f["size_bytes"] for f in files),
                  "files": files[:named] if named else files,
                  "unread": ["~/" * home + name_of(name) for name in sorted(set(unread))],
                  "others": {"count": others[0], "size_bytes": others[1],
                             "newest": [name for _, name in sorted(newest)[:-6:-1]]}}))
"""

# Copies the scratch disk. rsync does it as it is; the links that lead off the
# disk are left out there, and a second rsync puts the files behind them in
# their place, under the names they have on the scratch disk. Ends with rsync's
# exit code, or its 23 (not everything was copied) when a link leads to what may
# not be read. The lists go to rsync's stdin, because a folder can hold more links
# than a command line has room for. Run by sudo, the copy still belongs to the
# login user: Manifold reads it as that user later.
_COPY = _WALK + """
root, there, said = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])

asked_by = [os.environ.get(name, "") for name in ("SUDO_UID", "SUDO_GID")]
owner = ["--chown=" + ":".join(asked_by)] if os.geteuid() == 0 and all(asked_by) else []

def rsync(names, *options):
    given = b"".join(os.fsencode(n) + bytes(1) for n in names)
    try:
        return subprocess.run(["rsync", "--from0", *owner, *options, root + "/", there + "/"],
                              input=given).returncode
    except FileNotFoundError:
        sys.exit("rsync is not installed there")

def only(name):             # rsync takes some signs for wildcards
    if any(c in name for c in "*?["):
        name = "".join(chr(92) * (c in "*?[" + chr(92)) + c for c in name)
    return "/" + name

unread = []
behind = [(name, link) for name, _, _, link in walk(root, False, said["patterns"], unread) if link]
code = rsync({*said["leave_out"], *map(only, said["leave"]), *(only(link) for _, link in behind)},
             "-a", "--info=stats1", "--exclude-from=-")
# A name that begins with # would be a comment.
follow = ["./" + name for name, _ in behind if name not in said["leave"]]
if follow and code in (0, 24):
    code = rsync(follow, "-aL", "--ignore-missing-args", "--files-from=-") or code
if unread and code in (0, 24):
    print("cannot read", os.fsencode(unread[0]), file=sys.stderr)
    code = 23
sys.exit(code)
"""


# A file that did not change for this long is taken for complete.
FRESH_SECONDS = 5.0


def as_root(command: str) -> str:
    """The same command by sudo, for what the login user may not read. Clouds
    give that user sudo without a password; where one is asked for, it fails at
    once. "~" stays the login user's home folder."""
    return 'sudo -n env HOME="$HOME" ' + command


def look_for_files_command(root: str = EPHEMERAL_ROOT) -> str:
    """What is on the scratch disk, as one SSH command."""
    return shlex.join(["python3", "-c", _LOOK, root, "0", str(FRESH_SECONDS),
                       *VALUABLE_PATTERNS])


def copy_command(there: str, *, everything: bool = True, leave: Collection[str] = (),
                 root: str = EPHEMERAL_ROOT) -> str:
    """Copies the scratch disk to the folder `there`, as one SSH command.
    everything=False leaves out installed packages and the cache folder.
    `leave` names files whose copy stays as it is."""
    return shlex.join(["python3", "-c", _COPY, root, there, json.dumps({
        "patterns": VALUABLE_PATTERNS, "leave": sorted(leave),
        "leave_out": [] if everything else ["node_modules", "site-packages", "/cache"]})])


def copied_by(command: str) -> tuple[str, str] | None:
    """From where to where the copy_command in this one copies, for the demo's
    machine, which has no Python."""
    _, _, after = command.partition(shlex.quote(_COPY))
    root, there, *_ = shlex.split(after) or ("", "")
    return (root, there) if there else None


def look_in_home_command() -> str:
    """What a person would miss from the login user's home folder."""
    return shlex.join(["python3", "-c", _LOOK, "~", str(HOME_FILES_NAMED),
                       str(FRESH_SECONDS), *HOME_PATTERNS])


# Names from Windows archives are often not UTF-8. Python keeps such a byte as a
# lone half of a surrogate pair, which neither an answer nor a log can carry, and
# a Mac's disk does not take the byte itself. So "gr\xf6sse.pt" is "gr%F6sse.pt"
# wherever Manifold shows or saves it, and `real_name` is what the machine calls
# it (Phase 300).


def readable(name: str) -> str:
    return re.sub("[\udc80-\udcff]", lambda byte: f"%{ord(byte[0]) - 0xDC00:02X}", name)


def real_name(file: dict) -> str:
    """The path of a file that the look reported, as the machine knows it."""
    if "exact" in file:
        return unquote(file["exact"], errors="surrogateescape")
    return file["path"]


def shell_word(path: str) -> str:
    """shlex.quote for a path of a machine, whatever its bytes are."""
    if readable(path) == path:
        return shlex.quote(path)
    octal = re.sub(rb"[^A-Za-z0-9/._-]", lambda byte: b"\\%03o" % byte[0][0],
                   path.encode("utf-8", "surrogateescape"))
    return f"\"$(printf '{octal.decode()}')\""


def version(file: dict) -> tuple:
    """Two looks that say the same here saw the same content."""
    return file.get("size_bytes"), file.get("modified")


def what_was_found(said: str) -> tuple[dict, list[str]]:
    """The answer to either command: {"count", "size_bytes", "files",
    "others"}, and what could not be read. ValueError when it is no such
    answer."""
    try:
        answer = json.loads(said)
        others = {**{k: int(answer["others"][k]) for k in ("count", "size_bytes")},
                  "newest": [readable(name) for name in answer["others"].get("newest", ())]}
        files = [file if readable(file["path"]) == file["path"] else
                 {**file, "path": readable(file["path"]),
                  "exact": quote(file["path"], errors="surrogateescape")}
                 for file in answer["files"]]
        return ({"count": int(answer["count"]), "size_bytes": int(answer["size_bytes"]),
                 "files": files, "others": others},
                [readable(name) for name in answer["unread"]])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an answer: {exc}") from exc


def describe_size(size_bytes: int) -> str:
    """In the page's units (1024)."""
    size, unit = float(size_bytes), "bytes"
    for bigger in ("KB", "MB", "GB", "TB"):
        if size < 1024:
            break
        size, unit = size / 1024, bigger
    return f"{size:.0f} bytes" if unit == "bytes" else f"{size:.1f} {unit}"


def describe_home(home: dict) -> str:
    """"3 files, 3.8 GB, in the home folder". Logs and scripts there are
    said as well: nobody is asked about them alone (Phase 151), but they are
    gone with the machine all the same."""
    others = home.get("others") or {}
    what = []
    if home["count"]:
        what.append(f"{counted(home['count'], 'file')}, {describe_size(home['size_bytes'])}")
    if others.get("count"):
        what.append(describe_others(others))
    return f"{', and '.join(what)}, in the home folder"


def describe_others(others: dict) -> str:
    """"12 other files (logs, scripts and the like), 3.1 KB (the newest:
    repo/calc.py, notes.md)"."""
    names = others.get("newest")
    return (f"{counted(others['count'], 'other file')} (logs, scripts and the like), "
            f"{describe_size(others['size_bytes'])}"
            + (f" (the newest: {', '.join(names)})" if names else ""))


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


def not_read(path: str) -> dict:
    """A place that nobody could look into (a folder, or what a link leads to),
    in the form of a file that has to be saved: a copy of the whole scratch
    disk saves it, nothing else does. Its size and time are not known."""
    return {"path": path, "size_bytes": None, "modified": None, "unread": True}


def describe_unsaved(files: list[dict]) -> str:
    """'2 files and 1 place that cannot be read'"""
    closed = sum(1 for f in files if f.get("unread"))
    return " and ".join(
        ([counted(len(files) - closed, "file")] if len(files) > closed or not closed else [])
        + ([counted(closed, "place") + " that cannot be read"] if closed else []))


def in_scope(file: dict, scope: str) -> bool:
    """Does this unpersisted file fall inside the rescue scope?

    "all"     everything the look found valuable.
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
        if f.get("unread"):
            plan.skipped.append({**f, "reason": "it cannot be read"})
            continue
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
    marked fallback_ephemeral). The look finds the weights in there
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
        if any((path + "/" * bool(f.get("unread"))).startswith(root + "/")
               for root in roots):
            cache.append(f)
        else:
            keep.append(f)
    return keep, cache


def remote_path(rel_path: str) -> str:
    """Absolute path on the instance for a file the look reported.

    The machine reports paths relative to its scratch folder; a hostile or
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

    A Mac and Windows take "Model.pt" and "model.pt" for one file, Linux does
    not: the second was written over the first, and both counted as saved
    (Phase 299). What finds another name in its place gets one of its own,
    the same at every try: "model~1a2b3c.pt".
    """
    # Windows cannot have every name that Linux has: "10:30.log" there is a
    # part of the file "10".
    reserved = getattr(os.path, "isreserved", None)
    if reserved and ("\\" in rel_path or reserved(rel_path)):
        raise ValueError(f"Windows cannot have a file named {rel_path!r}")
    root = Path(local_dir).expanduser().resolve() / instance_id
    target = (root / rel_path.lstrip("/")).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"path escapes the rescue directory: {rel_path!r}")
    place = root
    for name in map(readable, target.relative_to(root).parts):
        if os.path.lexists(place / name) and name not in os.listdir(place):
            stem, dot, ending = name.partition(".")
            mark = hashlib.sha256(name.encode()).hexdigest()[:6]
            name = f"{stem}~{mark}{dot}{ending}"
        place /= name
    return place


def saved_as(local_dir: str, instance_id: str, rel_path: str) -> str | None:
    """The path of a saved file that did not get its own name (see local_path)."""
    place = local_path(local_dir, instance_id, rel_path)
    names = PurePosixPath(posixpath.normpath(rel_path.lstrip("/"))).parts
    return None if place.parts[-len(names):] == names else str(place)


# Where the rescue rsyncs scratch on the persistent filesystem. Under the
# filesystem's mount point; the single-instance path is exactly this, as
# it has always been.
BACKUP_DIR = "ephemeral-backup"

# A cluster id or rank that goes into a shell command line. Cluster ids
# are uuid hex; anything else is refused rather than quoted.
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def backup_destination(filesystem: str, launch: dict | None = None, *,
                       cluster_id: str | None = None,
                       node_rank: int | None = None) -> str:
    """The directory a rescue copies scratch into, one for every machine.

    A single instance: /lambda/nfs/<fs>/ephemeral-backup/<day>-<launch id>/.
    A cluster node: /lambda/nfs/<fs>/ephemeral-backup/<cluster_id>/n<rank>/.

    Machines share a filesystem, at the same time or one after the other, and
    a rescue copies the WHOLE scratch dir. In one shared folder two of them
    holding outputs/model.pt overwrite each other while both rescues report
    success, and the terminate that follows destroys the copy that lost.
    Phase 118 saw that for the nodes of a cluster; single instances shared
    ephemeral-backup/ itself until Phase 152. The launch id and not the cloud's
    instance id: on GCP that is a name, and it can come back.

    Raises ValueError for a part that is not plain (the path goes into a
    shell command); the rescue reports that as a failed sync, which leaves
    the files counted as unsaved.
    """
    base = f"/lambda/nfs/{filesystem}/{BACKUP_DIR}/"
    if launch is not None:
        folder = f"{(launch.get('launched_at') or 'undated')[:10]}-{launch['id']}"
        if not _SAFE_COMPONENT.match(folder):
            raise ValueError(f"cannot build a backup path from {folder!r}")
        return f"{base}{folder}/"
    if (cluster_id is None or node_rank is None
            or not _SAFE_COMPONENT.match(str(cluster_id))
            or isinstance(node_rank, bool) or not isinstance(node_rank, int)
            or node_rank < 0):
        raise ValueError(
            f"cannot build a per-node backup path from cluster "
            f"{cluster_id!r} and rank {node_rank!r}")
    return f"{base}{cluster_id}/n{node_rank}/"


def launch_of_backup(folder: str) -> str:
    """The launch of the single instance that has this folder in BACKUP_DIR."""
    return re.sub(r"^(\d{4}-\d\d-\d\d|undated)-", "", folder)


def measure_copies_command(filesystem: str) -> str:
    """How much storage all saved copies on this filesystem take, in KB, and on
    a second line how full it is."""
    there = f"/lambda/nfs/{filesystem}"
    return (f"du -sk {shlex.quote(f'{there}/{BACKUP_DIR}')} && "
            f"df -Pk {shlex.quote(there)} | tail -n 1")


def read_copies_size(stdout: str) -> int | None:
    """Bytes, from what `du -sk` printed. None when that is not a number."""
    first = stdout.split(maxsplit=1)[:1]
    return int(first[0]) * 1024 if first and first[0].isdecimal() else None


def read_use(stdout: str) -> int | None:
    """Bytes in use, from the line of `df -Pk` below that. None without one."""
    fields = stdout.strip().partition("\n")[2].split()
    return int(fields[2]) * 1024 if len(fields) > 2 and fields[2].isdecimal() else None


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
        parts.append(f"its scratch disk was copied to {synced}")
    copies = report.get("saved_copies")
    if copies:
        parts.append(f"copies from ended machines now take "
                     f"{describe_size(copies['size_bytes'])} on {copies['filesystem']}")
    if saved:
        got = report.get("downloaded_bytes", 0)
        parts.append(f"downloaded {counted(saved, 'file')}, {got / GIB:.2f} GiB")
        renamed = [f["saved_as"] for f in report["downloaded"] if f.get("saved_as")]
        if renamed:
            parts.append(f"{len(renamed)} of them under another name, because this "
                         f"computer takes names that differ only in upper and lower "
                         f"case for one: {', '.join(renamed[:5])}")
    if left:
        parts.append(f"{describe_unsaved(report['unsaved'])} could NOT be saved")
    late = report.get("too_late", [])
    if late:
        parts.append("files that were made or changed in the last seconds are not in "
                     "the copy as they were at the end: "
                     + ", ".join(f["path"] for f in late[:5])
                     + (f" and {len(late) - 5} more" if len(late) > 5 else ""))
    others = report.get("other_files")
    if others and others["count"] and not synced:
        parts.append(f"{describe_others(others)}, left behind"
                     + (f": {report['sync_error']}" if report.get("sync_error") else ""))
    cache = len(report.get("cache_not_saved", []))
    if cache:       # empty when the whole disk was copied
        # Said every time, so the record never reads as "nothing was
        # there": files were there, and they were left on purpose.
        parts.append(f"{counted(cache, 'model-cache file')} left behind "
                     f"(re-downloadable, declared a cache by their template)")
    return "; ".join(parts) or "nothing to rescue"
