"""Pure: the files a job needs, by its template's `needs_files` (Phase 313).

A job whose input was not on the filesystem ended with that, after its image of
many GB had been downloaded on a machine that costs money. The machine is asked
before that now.
"""

import re
import shlex

from . import volumes
from .templates import (PERSISTENT_TOKEN, PLACEHOLDER_RE, JobTemplate,
                        substitute_parameters)

NOT_THERE_EXIT = 66                     # sysexits.h: EX_NOINPUT
LOOK_AGAIN = (3, 5, 7)                  # seconds before each further look
NAMES = 20


def wanted(template: JobTemplate, parameters: dict) -> list[str]:
    """What has to be on the filesystem for this job, below its root. One whose
    parameter is empty is not needed; one with ".." in it is not looked for.

    A value that leads into a folder of the filesystem which the job may only
    read, like the model /data/models/mine, names something it needs too."""
    paths = []
    for text in template.needs_files:
        if any(parameters.get(name) in (None, "") for name in PLACEHOLDER_RE.findall(text)):
            continue
        path = substitute_parameters(text, parameters).removeprefix(f"{PERSISTENT_TOKEN}/")
        paths.append(path)
    for volume in template.volumes:
        if not volume.read_only or not volume.host.startswith(PERSISTENT_TOKEN) or (
                "{{" in volume.host):
            continue
        inside = volume.container.rstrip("/") + "/"
        for value in map(str, parameters.values()):
            # Only a whole value can have a blank in its path: "a=/x b=/y".
            for part in [value] if value.startswith(inside) else re.split(r"[\s,=]+", value):
                if part.startswith(inside):
                    paths.append("/".join((volume.host.removeprefix(PERSISTENT_TOKEN).strip("/"),
                                           part.removeprefix(inside).rstrip("/"))))
    return [path for path in dict.fromkeys(paths) if ".." not in path.split("/")]


def look_command(paths: list[str], filesystem: str) -> str:
    """Shell that ends with NOT_THERE_EXIT when one of these is missing, and
    says which one and what is in its folder instead.

    Only "No such file or directory" counts: what the login user may not look
    into can be there all the same, and while the filesystem is not mounted
    nobody can tell. "distill" is found when "distill.jsonl" is there, because
    templates let the ending be left out. The folder is read first, which makes
    a network disk ask what is new in it."""
    root = volumes.mount_path(filesystem)
    names = " ".join(shlex.quote(f"{root}/{path}") for path in paths)
    return (
        f"{volumes.mounted_probe(filesystem)} || exit 0; "
        f"for f in {names}; do there=$(ls -1p -- \"${{f%/*}}\" 2>/dev/null | "
        f"head -n {NAMES + 1}); "
        "LC_ALL=C ls -d -- \"$f\" 2>&1 >/dev/null | "
        "grep -q 'No such file or directory' || continue; "
        "ls -d -- \"$f\".* >/dev/null 2>&1 && continue; "
        f"printf '%s\\n' \"$f\" \"$there\"; exit {NOT_THERE_EXIT}; done; exit 0")


def cached_command(repo: str, folders: list[str]) -> str:
    """Shell that prints something when one of these folders has files of the
    model already, or when nobody can tell. A server loads those although
    HuggingFace refuses the model now."""
    name = shlex.quote("*" + repo.replace("/", "*") + "*")
    return (f"for d in {' '.join(map(shlex.quote, folders))}; do [ ! -e \"$d\" ] || "
            f"find \"$d\" -maxdepth 3 -iname {name} 2>&1 | head -n 1; done")


def what_is_missing(said: str, filesystem: str) -> str | None:
    """The sentence for the job, from what look_command printed."""
    path, *there = [line for line in said.splitlines() if line] or [""]
    root = f"{volumes.mount_path(filesystem)}/"
    if not path.startswith(root):
        return None
    path = path.removeprefix(root)
    folder = path.rpartition("/")[0]
    names = ", ".join(there[:NAMES]) + (", ..." if len(there) > NAMES else "")
    where = f"in {folder}" if folder else "at the top of it"
    return (f"The job did not run: {path} is not on {filesystem}. "
            + (f"What is {where}: {names}" if there else
               f"There is nothing {where}."))
