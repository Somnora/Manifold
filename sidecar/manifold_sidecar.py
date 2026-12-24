"""Answers one question about the GPU machine it runs on, and ends.

Manifold sends it over its SSH connection each time it wants to know something
(backend/app/sidecar_client.py). Nothing is installed or started on the machine
and nothing listens there: it needs Python 3.8 or later and no packages.

    python3 -c <this file> '{"ask": "list", "root_name": "persistent", "path": ""}'

It prints one line, {"answer": ...} or {"refused": "why"}. The questions:

    metrics   VRAM, utilization, temperature, and who is logged in
    recent    recently modified files on both disks
    list      one level of a folder (the file navigator)
    usage     how large each thing in a folder is
    delete    delete a file or a folder

Up to Phase 153 this was a web server that the boot script installed with pip.
On one machine type it never came up, and nobody could see why.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOTS = {"ephemeral": Path("/workspace/ephemeral"), "persistent": Path("/lambda/nfs")}

# A walk stops after this many entries: a model cache can have millions.
MAX_SCAN_ENTRIES = 20_000


class Refused(Exception):
    """The text is for the person who asked."""


def when(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(timespec="seconds")


def readable(name):
    """A file name that is not UTF-8 cannot be sent as it is."""
    return os.fsencode(name).decode("utf-8", "replace")


# -- the GPUs, and who is there ------------------------------------------------


def number(text):
    """None for what nvidia-smi does not know ("[N/A]")."""
    try:
        return int(float(text))
    except ValueError:
        return None


def read_gpus():
    try:
        done = subprocess.run(
            ["nvidia-smi", "--format=csv,noheader,nounits", "--query-gpu=index,name,"
             "memory.used,memory.total,utilization.gpu,temperature.gpu"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    except OSError:
        return []
    gpus = []
    for line in done.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 6:
            gpus.append({
                "index": number(parts[0]), "name": parts[1],
                "vram_used_mib": number(parts[2]), "vram_total_mib": number(parts[3]),
                "utilization_pct": number(parts[4]), "temperature_c": number(parts[5])})
    return gpus


def who_is_there(processes):
    """Editors and terminals that are connected, from the lines of `ps`.

    This very program is in that list, with its whole source, and must not be
    taken for an editor: the machine would never count as idle again. So only
    a program's name and its first argument count, and the names looked for
    are not written out here."""
    there = set()
    for line in processes.splitlines():
        start = " ".join(line.split(None, 2)[:2])
        there.update(name for name in ("vscode", "cursor") if name + "-server" in start)
        if start.startswith(("sshd:", "sshd-session:")) and "@pts" in start:
            there.add("ssh")
    return sorted(there)


def metrics(roots):
    try:
        processes = subprocess.run(["ps", "-eo", "args"], stdout=subprocess.PIPE).stdout
    except OSError:
        processes = b""
    gpus = read_gpus()
    said = {"active_ide_processes": who_is_there(processes.decode("utf-8", "replace")),
            "available": bool(gpus), "gpus": gpus, "at": when(datetime.now().timestamp())}
    return said if gpus else {**said, "error": "nvidia-smi shows no GPU"}


# -- the files -------------------------------------------------------------------


def inside(roots, root_name, path):
    """The place `path` names, or Refused when it is outside its root."""
    if root_name not in roots:
        raise Refused(f"unknown root '{root_name}'; use ephemeral or persistent")
    base = roots[root_name].resolve()
    place = (base / path.lstrip("/")).resolve()
    if place != base and base not in place.parents:
        raise Refused(f"path escapes the {root_name} root")
    return place


def recent(roots, hours, limit):
    """What jobs are producing: files changed in the last hours, newest first."""
    since = datetime.now().timestamp() - hours * 3600
    files, scanned, truncated = [], 0, False
    for name, base in roots.items():
        for path in base.rglob("*") if base.exists() else ():
            scanned += 1
            if scanned > MAX_SCAN_ENTRIES:
                truncated = True
                break
            try:
                if not path.is_file():
                    continue
                info = path.stat()
            except OSError:
                continue
            if info.st_mtime >= since:
                files.append({"root": name, "path": readable(path.relative_to(base)),
                              "size_bytes": info.st_size, "modified": when(info.st_mtime)})
    files.sort(key=lambda f: f["modified"], reverse=True)
    return {"files": files[:limit], "truncated": truncated, "hours": hours}


def list_folder(roots, root_name, path):
    """One level, folders first. How large a folder is, is for `usage`."""
    place = inside(roots, root_name, path)
    if not place.exists():
        raise Refused(f"{root_name}:{path or '/'} not found")
    if not place.is_dir():
        raise Refused(f"{root_name}:{path} is a file, not a directory")
    entries = []
    for entry in os.scandir(place):
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        folder = entry.is_dir(follow_symlinks=False)
        entries.append({"name": readable(entry.name), "is_dir": folder,
                        "size_bytes": 0 if folder else info.st_size,
                        "modified": when(info.st_mtime)})
    entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
    return {"root": root_name, "path": path, "entries": entries}


def usage(roots, root_name, path):
    """What fills the disk: each thing in a folder with all that is in it,
    heaviest first."""
    place = inside(roots, root_name, path)
    if not place.is_dir():
        raise Refused(f"{root_name}:{path or '/'} not found, or not a directory")
    children, scanned = [], 0
    for entry in os.scandir(place):
        size, count, waiting = 0, 0, [entry.path]
        while waiting and scanned <= MAX_SCAN_ENTRIES:
            here = Path(waiting.pop())
            scanned += 1
            try:
                if here.is_symlink():
                    continue
                if here.is_dir():
                    waiting.extend(here.iterdir())
                elif here.is_file():
                    size += here.stat().st_size
                    count += 1
            except OSError:
                continue
        children.append({"name": readable(entry.name),
                         "is_dir": entry.is_dir(follow_symlinks=False),
                         "total_bytes": size, "file_count": count})
    children.sort(key=lambda c: c["total_bytes"], reverse=True)
    return {"root": root_name, "path": path, "children": children,
            "truncated": scanned > MAX_SCAN_ENTRIES}


def why_not(place, said):
    """A folder with a file that a job still has open cannot go: the network
    disk keeps a hidden .nfsXXXX in its place, and then says "Directory not
    empty", which reads like a fault."""
    if any(sign in said.lower() for sign in ("not empty", "resource busy", ".nfs")):
        return Refused(
            "could not delete: a running job still has these files open; NFS keeps "
            "hidden .nfs* placeholders until that process exits. Stop the job using "
            f"this path, then delete again. ({said})")
    return Refused(f"could not delete {place.name}: {said}")


def delete(roots, root_name, path, recursive=False):
    folder, name = os.path.split(path.rstrip("/"))
    place = inside(roots, root_name, folder) / name
    link = place.is_symlink()       # the link goes, not what it points to
    if not link:
        place = inside(roots, root_name, path)
    if place == roots[root_name].resolve():
        raise Refused("refusing to delete a filesystem root")
    if not link and not place.exists():
        raise Refused(f"{root_name}:{path} not found")
    whole_folder = place.is_dir() and not link
    if whole_folder and not recursive:
        raise Refused(f"{path} is a directory; pass recursive=true to delete it and "
                      f"everything inside")
    try:
        if whole_folder:
            shutil.rmtree(place)
        else:
            place.unlink()
    except PermissionError:
        # A job's container writes as root. `place` is inside its root, and it
        # is one argument: no shell reads it.
        try:
            done = subprocess.run(["sudo", "-n", "rm", "-rf", "--", str(place)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  universal_newlines=True)
        except OSError as exc:
            raise why_not(place, str(exc))
        if done.returncode != 0:
            raise why_not(place, "even with elevated privileges: "
                                 + (done.stderr.strip() or "sudo rm failed"))
    except OSError as exc:
        raise why_not(place, str(exc))
    return {"deleted": f"{root_name}:{path}"}


# ----------------------------------------------------------------------------------

QUESTIONS = {"metrics": metrics, "recent": recent, "list": list_folder,
             "usage": usage, "delete": delete}


def reply(question, roots=ROOTS):
    asked = dict(question)
    try:
        return {"answer": QUESTIONS[asked.pop("ask")](roots, **asked)}
    except (Refused, OSError) as why:       # OSError: a folder nobody may read
        return {"refused": str(why)}


if __name__ == "__main__":
    question = json.loads(sys.argv[1])
    # Whoever asked has stopped waiting by then, and sshd stops nothing. What
    # is to be deleted is deleted all the same.
    seconds = question.pop("seconds")
    if question["ask"] != "delete":
        signal.alarm(seconds)
    print(json.dumps(reply(question)))
