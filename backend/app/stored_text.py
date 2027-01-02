"""A text file on a filesystem, read and changed without a machine (Phase 663).

"A lower micro_batch_size in its config", says a training that did not fit on its GPU.
The config is a file on the filesystem: it was downloaded, changed in some program and
uploaded again. What a job wrote could only be looked at the same way.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import posixpath

import yaml

from .job_files import place
from .storage import StorageClient
from .strict_yaml import read_yaml

# Of a longer file only the beginning is shown, and such a one is not changed here.
SHOWN = 400_000


class NoText(Exception):
    """The file is not one that a person reads."""


class NotSaved(Exception):
    """Nothing was written. Says why."""


def _bytes(storage: StorageClient, key: str) -> tuple[bytes, int]:
    """The first bytes of it, one more than are shown, and how many it has."""
    reading, data = storage.read(key), b""
    try:
        while len(data) <= SHOWN and (piece := reading.read(SHOWN + 1 - len(data))):
            data += piece
        return data, reading.total
    finally:
        reading.close()


def _mark(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(storage: StorageClient, key: str) -> dict:
    """Its text. `mark` is there when that is all of it: whoever changes the file says
    with it which one they read. KeyError when there is none of that name."""
    seen = storage.look(key)
    if seen is None:
        raise KeyError(key)
    data, size = _bytes(storage, key)
    whole = len(data) <= SHOWN
    try:
        # A letter that is cut in two at the end is left out.
        text = codecs.getincrementaldecoder("utf-8")().decode(data[:SHOWN], final=whole)
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise NoText(f"{key} is not a text file, so it cannot be shown here. Download it "
                     f"to open it in a program that knows it.")
    if not whole and "\n" in text:
        text = text[:text.rindex("\n") + 1]
    return {"key": key, "text": text, "size_bytes": size, "last_modified": seen.last_modified,
            **({"mark": _mark(data)} if whole else {"shown_bytes": len(text.encode())})}


def save(storage: StorageClient, key: str, text: str, mark: str = "") -> dict:
    """Write it. `mark`: of the file that was read, whose place this takes. Without one
    it is a new file."""
    try:
        key, data = place(key), text.encode("utf-8")
    except UnicodeEncodeError:
        raise NotSaved("it has a character in it that no text file can have") from None
    except ValueError as exc:
        raise NotSaved(f"{key!r} is no place on the filesystem: {exc}") from None
    if len(data) > SHOWN:
        raise NotSaved(f"it has {len(data):,} bytes, and a file that is changed here has "
                       f"{SHOWN:,} at most. Change it on your computer and upload it")
    try:
        before = _bytes(storage, key)[0]
    except KeyError:
        before = None
    if mark and before is None:
        raise NotSaved(f"{key} is not there any more. Give it another name to keep what "
                       f"stands here")
    if mark and _mark(before) != mark:
        raise NotSaved(f"{key} has changed since you opened it. Open it again, or give this "
                       f"one another name")
    if not mark and before is not None:
        raise NotSaved(f"there is a file {key} already. Give this one another name")
    storage.put(key, data)
    wrong = what_is_wrong(key, text)
    return {"key": key, "mark": _mark(data), "size_bytes": len(data),
            **({"wrong": wrong} if wrong else {})}


def what_is_wrong(name: str, text: str) -> str:
    """What a program that reads this file stumbles over, or "". Somebody may not be
    done with it yet, so it is saved all the same."""
    kind = posixpath.splitext(name)[1].lower()
    try:
        if kind in (".yaml", ".yml"):
            lost = read_yaml(text)[1]
            return f"a key stands in it twice, and the later one counts: {', '.join(lost)}" if lost else ""
        if kind == ".json":
            json.loads(text)
        if kind == ".jsonl":
            for number, line in enumerate(text.split("\n"), 1):
                if line.strip():
                    try:
                        json.loads(line)
                    except ValueError as exc:
                        return f"line {number} is not valid JSON: {getattr(exc, 'msg', exc)}"
    except json.JSONDecodeError as exc:
        return f"it is not valid JSON: line {exc.lineno}, {exc.msg}"
    except yaml.YAMLError as exc:
        at = getattr(exc, "problem_mark", None)
        where = f"line {at.line + 1}, " if at else ""
        return f"it is not valid YAML: {where}{getattr(exc, 'problem', None) or exc}"
    except (ValueError, RecursionError) as exc:     # a date such as 2026-13-45
        return f"it cannot be read: {exc}"
    return ""
