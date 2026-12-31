"""What a model of one's own is, before a machine runs (Phase 625).

A model that a job wrote is in `models/` of a filesystem. Lambda's storage shows
the files there without a machine, and they are the same ones that a repo on
HuggingFace has. So the same reader looks at them (hf_lookup.py): how large the
model is, its layers, its chat template. Before, its size was guessed from its name.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import time
from collections.abc import Awaitable, Callable

from fastapi.concurrency import run_in_threadpool

from .hf_lookup import local_metadata, read_files
from .localmodels import facts_in
from .storage import StorageClient, StorageError

logger = logging.getLogger(__name__)

LOOK_SECONDS = 20.0             # for all of it, with somebody in front of the form
KEPT_SECONDS = 60.0             # a deploy asks what its plan has asked
NO_KEYS = ("Manifold reads how large a model on a filesystem is when it has Lambda's S3 "
           "keys. They are saved under Settings, S3 storage keys.")
MOST_FILES = 2000
MOST_BYTES = 30_000_000         # of a JSON file: the index of a large model has a few MB
HEADER_BYTES = 1_000_000        # of a GGUF file; the words of its tokenizer come after that
# The kinds in which every layer keeps the whole conversation. What another kind
# keeps does not follow from these few numbers.
_PLAIN = ("llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe")


def _read(storage: StorageClient, key: str, size: int) -> bytes:
    reading = storage.read(key)
    try:
        read = bytearray()
        while len(read) < size and (piece := reading.read(min(size - len(read), 1 << 20))):
            read += piece
        return bytes(read)
    finally:
        reading.close()


async def look(storage: StorageClient, path: str) -> dict | None:
    """What inspect_model says about a repo, for a path under /data/models. None when
    nothing is there; StorageError when Lambda does not say."""
    key = path.removeprefix("/data/").rstrip("/")
    if key.lower().endswith(".gguf"):
        return await _gguf(storage, path, key)
    found = await run_in_threadpool(storage.list_files, f"{key}/", MOST_FILES)
    sizes = {file.key.removeprefix(f"{key}/"): file.size_bytes for file in found}
    if not sizes:
        return None

    async def text(name: str) -> str:
        if not 0 < sizes.get(name, 0) <= MOST_BYTES:
            return ""
        try:
            data = await run_in_threadpool(_read, storage, f"{key}/{name}", MOST_BYTES)
        except (KeyError, StorageError):    # the sizes alone are worth telling
            logger.debug("%s/%s not read", key, name, exc_info=True)
            return ""
        return data.decode("utf-8", "replace")

    api = {"siblings": [{"rfilename": name, "size": size} for name, size in sizes.items()],
           "config": {"chat_template_jinja": await text("chat_template.jinja")}}
    try:
        api["config"]["tokenizer_config"] = json.loads(
            await text("tokenizer_config.json") or "{}")
    except ValueError:
        pass                    # its chat template stays unknown

    async def fetch(url: str, _headers: dict) -> tuple[int, object]:
        if url.endswith("?blobs=true"):
            return 200, api
        said = await text(url.partition("/resolve/main/")[2])
        return (200, json.loads(said)) if said else (404, None)
    return _ours(await read_files(path, fetch))


async def _gguf(storage: StorageClient, path: str, key: str) -> dict | None:
    file = await run_in_threadpool(storage.look, key)
    if file is None:
        return None
    try:
        start = await run_in_threadpool(_read, storage, key, HEADER_BYTES)
    except (KeyError, StorageError):
        start = b""
    facts = facts_in(io.BytesIO(start))
    kind = facts.get("general.architecture")

    def fact(name: str) -> int | None:
        value = facts.get(f"{kind}.{name}")
        return value if type(value) is int and value > 0 else None

    api = {"siblings": [{"rfilename": key.rpartition("/")[2], "size": file.size_bytes}],
           "gguf": {"architecture": kind, "context_length": fact("context_length")}}

    async def fetch(url: str, _headers: dict) -> tuple[int, object]:
        return (200, api) if url.endswith("?blobs=true") else (404, None)
    meta = _ours(await read_files(path, fetch))
    layers, heads, width = (
        fact("block_count"), fact("attention.head_count"), fact("embedding_length"))
    if kind in _PLAIN and layers and heads and width:
        meta.update(num_hidden_layers=layers, num_attention_heads=heads, hidden_size=width,
                    num_key_value_heads=fact("attention.head_count_kv") or heads,
                    head_dim=fact("attention.key_length") or width // heads)
    return meta


def _ours(meta: dict) -> dict:
    """The same in the words for a model of one's own: no repo, nobody to ask."""
    return {**meta, "source": "local",
            "notes": [note for note in meta["notes"] if "the repo has no" not in note]}


class NoKeys(Exception):
    """Nobody saved the keys for Lambda's storage, or it has none for that region."""


class OwnModels:
    """Finds a model of one's own on the filesystems of Lambda.

    `filesystems` answers their names, and `storage_for(name)` how to read one: NoKeys
    when it cannot be. `made_up`: the jobs of the demo wrote nothing, so that a model is
    not there says nothing."""

    def __init__(self, filesystems: Callable[[], Awaitable[list[str]]],
                 storage_for: Callable[[str], Awaitable[StorageClient]], *,
                 made_up: bool = False, clock: Callable[[], float] = time.monotonic):
        self._filesystems = filesystems
        self._storage_for = storage_for
        self._made_up = made_up
        self._clock = clock
        self._kept: dict[tuple, tuple[float, dict]] = {}

    async def find(self, path: str, filesystem: str | None = None) -> dict:
        """What is known about it: `filesystem` says where it is, `refused` that it is not
        where somebody said, `unread` why nobody can tell. Never raises."""
        now = self._clock()
        self._kept = {key: kept for key, kept in self._kept.items() if kept[0] > now}
        if (path, filesystem) not in self._kept:
            try:
                meta = await asyncio.wait_for(self._find(path, filesystem), LOOK_SECONDS)
            except TimeoutError:
                meta = _unread(path, "Lambda's storage did not answer in time, so how large "
                                     "the model is could not be read.")
            except Exception as exc:    # noqa: BLE001 - a plan reports, never 500s
                logger.warning("%s could not be looked for: %s", path, type(exc).__name__)
                meta = _unread(path, "")
            if not meta.get("filesystem"):      # a job may be about to write it, and
                return meta                     # somebody about to save the keys
            self._kept[path, filesystem] = (now + KEPT_SECONDS, meta)
        return copy.deepcopy(self._kept[path, filesystem][1])

    async def _find(self, path: str, filesystem: str | None) -> dict:
        names = await self._filesystems()
        if filesystem:                  # one of Google's cannot be read without a machine
            names = [name for name in names if name == filesystem]
        found, why = {}, ""
        for name in names:
            try:
                if meta := await look(await self._storage_for(name), path):
                    found[name] = meta
            except NoKeys:
                why = NO_KEYS
            except StorageError as exc:
                why = str(exc)
        if len(found) == 1:
            [(name, meta)] = found.items()
            return {**meta, "filesystem": name}
        if found:
            return _unread(path, f"{path} is on {' and on '.join(found)}: say which one is "
                                 f"meant with filesystem.")
        if why or not names or self._made_up:
            return _unread(path, why)
        why = (f"Lambda's storage shows no {path.removeprefix('/data/')} on "
               f"{' or '.join(names)}.")
        if not filesystem:              # it can be on a volume of Google
            return _unread(path, why)
        return {**local_metadata(path), "refused": why}


def _unread(path: str, why: str) -> dict:
    return {**local_metadata(path), "unread": why or None}
