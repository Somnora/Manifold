"""Pure: the files a job needs, by its template's `needs_files` (Phase 313).

A job whose input was not on the filesystem ended with that, after its image of
many GB had been downloaded on a machine that costs money. The machine is asked
before that now.
"""

import re
import shlex

import yaml

from . import volumes
from .templates import (PERSISTENT_TOKEN, PLACEHOLDER_RE, JobTemplate,
                        substitute_parameters)

NOT_THERE_EXIT = 66                     # sysexits.h: EX_NOINPUT
LOOK_AGAIN = (3, 5, 7)                  # seconds before each further look
NAMES = 20
CONFIG_BYTES = 200_000
DID_NOT_RUN = "The job did not run: "
_PATTERN = re.compile(r"[*?\[{$]")


def wanted(template: JobTemplate, parameters: dict) -> list[str]:
    """What has to be on the filesystem for this job, below its root. One whose
    parameter is empty is not needed; one with ".." in it is not looked for.

    A value that leads into a folder of the filesystem which the job may only
    read, like the model /data/models/mine, names something it needs too."""
    paths = []
    for text in template.needs_files:
        if any(parameters.get(name) in (None, "") for name in PLACEHOLDER_RE.findall(text)):
            continue
        # One that ends with a slash is a folder (_files_of in templates.py).
        path = substitute_parameters(text.rstrip("/"), parameters).removeprefix(
            f"{PERSISTENT_TOKEN}/")
        paths.append(path)
    return _looked_for(paths + _inside(template, parameters.values()))


def _looked_for(paths: list[str]) -> list[str]:
    return [path for path in dict.fromkeys(paths) if ".." not in path.split("/")]


def _inside(template: JobTemplate, values) -> list[str]:
    """What these values name in the folders that the job may only read."""
    paths = []
    for volume in template.volumes:
        if not volume.read_only or not volume.host.startswith(PERSISTENT_TOKEN) or (
                "{{" in volume.host):
            continue
        inside = volume.container.rstrip("/") + "/"
        for value in map(str, values):
            # Only a whole value can have a blank in its path: "a=/x b=/y".
            for part in [value] if value.startswith(inside) else re.split(r"[\s,=]+", value):
                if part.startswith(inside):
                    paths.append("/".join((volume.host.removeprefix(PERSISTENT_TOKEN).strip("/"),
                                           part.removeprefix(inside).rstrip("/"))))
    return paths


def configs(template: JobTemplate, parameters: dict) -> list[str]:
    """The YAML files among what the job needs: a training's config, which
    names its dataset and its model (Phase 315)."""
    return [path for path in wanted(template, parameters) if path.endswith((".yaml", ".yml"))]


def read_command(path: str, filesystem: str) -> str:
    return (f"head -c {CONFIG_BYTES} -- "
            f"{shlex.quote(f'{volumes.mount_path(filesystem)}/{path}')}")


def rows_command(path: str, filesystem: str, rows: int) -> str:
    """Shell that prints the first rows of a file, an empty line for an empty file, and
    fails when it cannot be read. By rows, so that mostly no letter is cut in two."""
    file = shlex.quote(f"{volumes.mount_path(filesystem)}/{path}")
    return (f"[ -f {file} ] && [ -r {file} ] || exit 1; [ -s {file} ] || echo; "
            f"head -n {rows} -- {file} | head -c {CONFIG_BYTES}")


def read_by(command: str) -> tuple[str, int | None] | None:
    """(file on the machine, rows) of read_command and rows_command, for the made-up
    machine of the demo. None for any other command."""
    found = re.match(r"head -c \d+ -- (.+)", command) or re.match(
        r"\[ -f .*; head -n (?P<rows>\d+) -- (.+) \| head -c \d+", command)
    if found is None:
        return None
    rows = found.groupdict().get("rows")
    return shlex.split(found[found.lastindex])[0], rows and int(rows)


def on_filesystem(path: str, template: JobTemplate) -> list[str]:
    """Where a file that a config names lies, below the root of the filesystem. Nothing for
    one that the job could also write, and for a pattern."""
    return [found for found in _looked_for(_inside(template, [path]))
            if not _PATTERN.search(found)]


def named_in(text: str, template: JobTemplate) -> tuple[list[str], str]:
    """(files, model): what a config names in the folders that the job may only
    read, and its base_model. Patterns and values that the program fills in
    itself are left out, and so is a file that is no YAML."""
    try:
        config = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, RecursionError):
        return [], ""
    values, seen, left = [], set(), [config]
    while left:                         # an anchor can stand in it many times
        part = left.pop()
        if isinstance(part, str):
            values.append(part)
        elif isinstance(part, (dict, list)) and id(part) not in seen:
            seen.add(id(part))
            left += part.values() if isinstance(part, dict) else part
    files = [path for path in _inside(template, sorted(values)) if not _PATTERN.search(path)]
    model = config.get("base_model") if isinstance(config, dict) else None
    return _looked_for(files), model if isinstance(model, str) else ""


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
    model already, or a token of its own, or when nobody can tell. A job loads
    such a model although HuggingFace refuses it to us now."""
    name = shlex.quote("*" + repo.replace("/", "*") + "*")
    return (f"for d in {' '.join(map(shlex.quote, folders))}; do "
            f"[ ! -s \"$d/token\" ] || echo token; [ ! -e \"$d\" ] || "
            f"find \"$d\" -maxdepth 3 -iname {name} 2>&1 | head -n 1; done")


def room_command(repo: str, folder: str, filesystem: str | None) -> str:
    """Shell that prints how full the disk of this folder is, and how much of
    the model lies there already (Phase 316). The folder need not be there yet."""
    mounted = f"{volumes.mounted_probe(filesystem)} || exit 0; " if filesystem else ""
    name = shlex.quote("*" + repo.replace("/", "*") + "*")
    return (f"{mounted}d={shlex.quote(folder)}; p=$d; "
            "while [ \"$p\" ] && [ ! -e \"$p\" ]; do p=${p%/*}; done; "
            "LC_ALL=C df -Pk \"${p:-/}\" | tail -n 1; "
            f"LC_ALL=C find \"$d\" -maxdepth 3 -iname {name} -exec du -sk {{}} + 2>&1")


def room_gb(said: str) -> tuple[float, float] | None:
    """(free, there) from what room_command printed, or None when nobody can
    tell. What df calls available leaves out a part that is kept for root, and
    a container writes as root."""
    disk, *there = [line for line in said.splitlines() if line.strip()] or [""]
    try:
        blocks, used = map(int, disk.split()[1:3])
        there = sum(int(line.split()[0]) for line in there
                    if not line.endswith("No such file or directory"))
    except ValueError:
        return None
    return (blocks - used) * 1024 / 1e9, there * 1024 / 1e9


def what_is_missing(said: str, filesystem: str) -> str | None:
    """The sentence for the job, from what look_command printed."""
    path, *there = [line for line in said.splitlines() if line] or [""]
    root = f"{volumes.mount_path(filesystem)}/"
    if not path.startswith(root):
        return None
    return f"{DID_NOT_RUN}{not_on(filesystem, path.removeprefix(root), there)}"


def not_on(filesystem: str, path: str, there: list[str]) -> str:
    """`there`: what is in its folder instead, which mostly shows the right name."""
    folder = path.rpartition("/")[0]
    names = ", ".join(there[:NAMES]) + (", ..." if len(there) > NAMES else "")
    where = f"in {folder}" if folder else "at the top of it"
    return (f"{path} is not on {filesystem}. "
            + (f"What is {where}: {names}" if there else f"There is nothing {where}."))
