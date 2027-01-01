"""Answers one question about the GPU machine it runs on, and ends.

Manifold sends it over its SSH connection each time it wants to know something
(backend/app/sidecar_client.py). Nothing is installed or started on the machine
and nothing listens there: it needs Python 3.8 or later and no packages.

    python3 -c <this file> '{"ask": "list", "root_name": "persistent", "path": ""}'

It prints one line, {"answer": ...} or {"refused": "why"}. The questions:

    metrics   VRAM, utilization, temperature, and who is logged in
    programs  what works without the GPU: a compile, a download
    disks     how full the disks are
    recent    recently modified files on both disks
    list      one level of a folder (the file navigator)
    tree      every file below a folder, for a download
    usage     how large each thing in a folder is
    delete    delete a file or a folder

Up to Phase 153 this was a web server that the boot script installed with pip.
On one machine type it never came up, and nobody could see why.
"""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

ROOTS = {"ephemeral": Path("/workspace/ephemeral"), "persistent": Path("/lambda/nfs")}

# A walk stops after this many entries: a model cache can have millions.
MAX_SCAN_ENTRIES = 20_000
MAX_TREE_FILES = 100_000


class Refused(Exception):
    """The text is for the person who asked."""


class Closed(Refused):
    """The login user may not read it. Root may, and is asked next."""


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


# -- what works without the GPU ----------------------------------------------------

BUSY_CORES = 0.5                # a program that computes uses a whole one
BUSY_WRITING = 1_000_000        # bytes a second: a download, a copy, a file being unpacked
LOOKING_ON = {"watch", "top", "htop", "btop", "nvtop", "nvitop", "nvidia-smi"}


def read_programs(proc):
    """{pid: (name, parent, CPU seconds with those of its ended children,
    bytes written or None)}. What was written is told to the owner only."""
    programs = {}
    for place in proc.glob("[0-9]*"):
        try:
            start, _, rest = (place / "stat").read_bytes().rpartition(b")")
        except OSError:
            continue                # it has ended
        try:
            io = (place / "io").read_text()
            written = int(io.split("wchar:")[1].split()[0])
        except (OSError, IndexError):
            written = None
        rest = rest.split()
        programs[int(place.name)] = (
            start.partition(b"(")[2].decode("utf-8", "replace"), int(rest[1]),
            sum(map(int, rest[11:15])) / os.sysconf("SC_CLK_TCK"), written)
    return programs


def on_the_gpus():
    """The programs that hold memory on a GPU. An empty list while memory is
    in use is no answer: they may run where nvidia-smi cannot name them."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--format=csv,noheader", "--query-compute-apps=pid"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    except OSError:
        return set()                # no NVIDIA driver, so nothing is on a GPU
    pids = done.stdout.split()
    in_use = any((gpu["vram_used_mib"] or 0) > 1000 for gpu in read_gpus())
    if done.returncode or not all(map(str.isdigit, pids)) or (in_use and not pids):
        raise Refused("nvidia-smi does not say which programs use the GPUs")
    return set(map(int, pids))


def is_a_service(proc, pid):
    """One of the machine's own: Docker, updates, sshd. Not what a person
    started in a terminal, and not what runs in a container."""
    try:
        groups = (proc / str(pid) / "cgroup").read_text().splitlines()
    except OSError:
        return True                 # it has ended
    return any(":/system.slice/" in g and g.endswith(".service") for g in groups)


def programs(roots, proc=Path("/proc"), seconds=1.0):
    """Programs that use the CPU or write a lot right now, busiest first.

    What holds a GPU is left out, with whatever started it. How much it does
    is seen on the GPU, and a model server that nobody uses can keep a CPU
    core busy for days. So are the programs that only look on, and this one."""
    if not proc.is_dir():
        raise Refused("this machine does not say what is running")
    began, before = time.monotonic(), read_programs(proc)
    apart = on_the_gpus() | {os.getpid()}
    time.sleep(max(0.0, seconds - (time.monotonic() - began)))
    after, passed = read_programs(proc), time.monotonic() - began
    for pid in list(apart):
        while pid in after and after[pid][1] not in apart:
            pid = after[pid][1]
            apart.add(pid)
    busy = []
    for pid, (name, parent, cpu, written) in after.items():
        if pid not in before or pid in apart or name in LOOKING_ON or 2 in (pid, parent):
            continue                # 2: the kernel's own
        _, _, cpu_before, written_before = before[pid]
        cores = (cpu - cpu_before) / passed
        writes = None if None in (written, written_before) else (
            written - written_before) / passed
        if (cores >= BUSY_CORES or (writes or 0) >= BUSY_WRITING) \
                and not is_a_service(proc, pid):
            busy.append({"name": name, "cpu_cores": round(cores, 1),
                         "written_per_second": None if writes is None else int(writes)})
    busy.sort(key=lambda p: (p["cpu_cores"], p["written_per_second"] or 0), reverse=True)
    return {"programs": busy[:5], "count": len(busy)}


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


def disks(roots, others=("~", "/var/lib/docker")):
    """How full each disk is that jobs write to: scratch, the home folder,
    Docker's images, and every volume. Each disk once, under the first name."""
    places = [roots["ephemeral"], *(Path(p).expanduser() for p in others)]
    if roots["persistent"].is_dir():
        places += sorted(p for p in roots["persistent"].iterdir() if p.is_mount())
    said, seen = [], set()
    for place in places:
        try:
            disk, space = place.stat().st_dev, shutil.disk_usage(place)
        except OSError:
            continue                # not there
        if disk not in seen:
            seen.add(disk)
            said.append({"path": str(place), "total_bytes": space.total,
                         "used_bytes": space.used, "free_bytes": space.free})
    return {"disks": said}


def recent(roots, hours, limit):
    """What jobs are producing: files changed in the last hours, newest first.

    Each disk has its share of the walk, and what lies near the top comes first:
    a model cache on one disk used up all of it, and a job's results on the
    other were never looked at."""
    since = time.time() - hours * 3600
    disks = [os.path.realpath(base) for base in roots.values()]
    files, shut, truncated, left = [], 0, False, MAX_SCAN_ENTRIES
    for done, (name, base) in enumerate(roots.items()):
        share = left // (len(roots) - done)
        left -= share
        waiting = deque([str(base)] if base.exists() else [])
        while waiting and share > 0:
            try:
                with os.scandir(waiting.popleft()) as found:
                    entries = list(islice(found, share + 1))
            except PermissionError:
                shut += 1
                continue
            except OSError:
                continue                # it went away just now
            truncated = truncated or len(entries) > share
            for entry in entries[:share]:
                share -= 1
                try:
                    if entry.is_dir(follow_symlinks=False):
                        # mkfs makes this one, for root. No job writes there.
                        if entry.name != "lost+found":
                            waiting.append(entry.path)
                        continue
                    if not entry.is_file():
                        continue
                    info = entry.stat()
                except OSError:
                    continue
                if info.st_mtime >= since and (
                        not entry.is_symlink() or within(disks, entry.path)):
                    files.append({
                        "root": name, "path": readable(os.path.relpath(entry.path, base)),
                        "size_bytes": info.st_size, "modified": when(info.st_mtime)})
        left += share                   # what one disk does not need
        truncated = truncated or bool(waiting)
    files.sort(key=lambda f: f["modified"], reverse=True)
    return {"files": files[:limit], "truncated": truncated, "hours": hours,
            "unreadable_folders": shut, **({"closed": True} if shut else {})}


def within(disks, path):
    """Whether a link leads to something on these disks. Root may ask as well,
    and has no business elsewhere."""
    place = os.path.realpath(path)
    return any(place.startswith(disk + os.sep) for disk in disks)


def list_folder(roots, root_name, path):
    """One level, folders first. How large a folder is, is for `usage`: it has no
    size here. A 0 told an agent that there is nothing in it (Phase 650)."""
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
                        "size_bytes": None if folder else info.st_size,
                        "modified": when(info.st_mtime)})
    entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
    return {"root": root_name, "path": path, "entries": entries}


def tree(roots, root_name, path):
    """Every file below a folder with its size and time, for a download that
    asks for what it lacks. What cannot be downloaded is in `left_out`."""
    place = inside(roots, root_name, path)
    if not place.is_dir():
        raise Refused(f"{root_name}:{path or '/'} not found")
    files, links, left_out, unreadable = [], [], [], []
    for here, folders, names in os.walk(
            place, onerror=lambda exc: unreadable.append(exc.filename)):
        for name in sorted(folders + names):
            whole = os.path.join(here, name)
            below = os.path.relpath(whole, place)
            try:
                info = os.lstat(whole)
            except OSError:
                continue            # it went away just now
            if below != readable(below):
                left_out.append(readable(below))
            elif stat.S_ISLNK(info.st_mode):
                links.append(below)
            elif stat.S_ISREG(info.st_mode):
                files.append([below, info.st_size, int(info.st_mtime)])
                if not os.access(whole, os.R_OK):
                    unreadable.append(whole)
            elif name in names:     # a socket, a pipe
                left_out.append(below)
        folders.sort()
        if len(files) > MAX_TREE_FILES:
            raise Refused(f"it has more than {MAX_TREE_FILES:,} files; pack it "
                          f"into one archive there")
    if unreadable:
        raise Closed(f"{readable(unreadable[0])} cannot be read by the login user, "
                     f"so it would be missing. A container that runs as root may "
                     f"have written it; `sudo chown -R $USER` makes it readable")
    return {"files": files, "links": links, "left_out": left_out}


def usage(roots, root_name, path):
    """What fills the disk: each thing in a folder with all that is in it,
    heaviest first."""
    place = inside(roots, root_name, path)
    if not place.is_dir():
        raise Refused(f"{root_name}:{path or '/'} not found, or not a directory")
    children, scanned, closed = [], 0, False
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
            except PermissionError:
                closed = True       # the sizes are too small
            except OSError:
                continue
        children.append({"name": readable(entry.name),
                         "is_dir": entry.is_dir(follow_symlinks=False),
                         "total_bytes": size, "file_count": count})
    children.sort(key=lambda c: c["total_bytes"], reverse=True)
    return {"root": root_name, "path": path, "children": children,
            "truncated": closed or scanned > MAX_SCAN_ENTRIES,
            **({"closed": True} if closed else {})}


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

QUESTIONS = {"metrics": metrics, "programs": programs, "disks": disks,
             "recent": recent, "list": list_folder, "tree": tree, "usage": usage,
             "delete": delete}


def reply(question, roots=ROOTS):
    """`closed` beside the answer: root would see more, and is asked then."""
    asked = dict(question)
    try:
        answer = QUESTIONS[asked.pop("ask")](roots, **asked)
        closed = answer.pop("closed", False)
        return {"answer": answer, **({"closed": True} if closed else {})}
    except (Closed, PermissionError) as why:
        return {"refused": str(why), "closed": True}
    except (Refused, OSError) as why:
        return {"refused": str(why)}


if __name__ == "__main__":
    question = json.loads(sys.argv[1])
    # Whoever asked has stopped waiting by then, and sshd stops nothing. What
    # is to be deleted is deleted all the same.
    seconds = question.pop("seconds")
    if question["ask"] != "delete":
        signal.alarm(seconds)
    print(json.dumps(reply(question)))
