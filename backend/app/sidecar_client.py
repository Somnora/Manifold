"""What Manifold asks a GPU machine about itself: its GPUs and its files.

`RealSidecarClient` runs sidecar/manifold_sidecar.py on the machine, over the
managed SSH connection, once for each question. Nothing is installed there and
nothing listens, so it answers on every machine that SSH reaches, also on one
that Manifold did not launch, and it is always the version of this backend.

`MockSidecarClient` serves canned metrics and unpersisted files for tests
and mock mode — including the termination-interception demo.
"""

from __future__ import annotations

import abc
import asyncio
import functools
import json
import math
import shlex
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from .config import RESOURCE_ROOT
from .data_safety import as_root


EVERY = 3.0         # seconds between two readings of the live chart
GRACE = 5           # seconds that the program outlives the wait for its answer


class SidecarError(Exception):
    """The machine did not answer."""


class SidecarRefused(SidecarError):
    """It answered, and the answer is no: not there, not allowed."""


@functools.lru_cache(maxsize=1)
def program() -> str:
    return (RESOURCE_ROOT / "sidecar" / "manifold_sidecar.py").read_text(
        encoding="utf-8")


def question(ask: str, *, seconds: int, **details) -> str:
    """One question as an SSH command. The program ends itself soon after
    `seconds`: a command nobody waits for any more is not stopped by sshd."""
    return shlex.join(["python3", "-c", program(),
                       json.dumps({"ask": ask, "seconds": seconds + GRACE, **details})])


class SidecarClient(abc.ABC):
    async def unpersisted_files(self) -> dict:
        """The files a mock machine says are on its scratch disk. On a real
        one the orchestrator looks itself (data_safety)."""
        raise SidecarError("nothing but a look at the disk can say that")

    @abc.abstractmethod
    async def recent_files(self, *, hours: float = 24, limit: int = 50) -> dict:
        """Recently modified files across ephemeral + persistent mounts."""

    @abc.abstractmethod
    async def metrics(self) -> dict: ...

    async def programs(self) -> dict:
        """What works there without the GPU: {programs, count}. Raises where
        that cannot be told."""
        raise SidecarError("this machine does not say what is running")

    async def disks(self) -> dict:
        """How full its disks are:
        {disks: [{path, total_bytes, used_bytes, free_bytes}]}.
        Raises where that cannot be told."""
        raise SidecarError("this machine does not say how full its disks are")

    @abc.abstractmethod
    def metrics_stream(self) -> AsyncIterator[dict]:
        """Yield metrics payloads until cancelled."""

    # -- file navigator ---------------------------------------------------------

    @abc.abstractmethod
    async def list_dir(self, root_name: str, path: str) -> dict:
        """One directory level: {root, path, entries}."""

    async def files_below(self, root_name: str, path: str) -> dict:
        """Every file below a folder: {files: [[name, bytes, time]], links,
        left_out}. SidecarRefused when it cannot be had."""
        raise SidecarError("this machine does not list whole folders")

    @abc.abstractmethod
    async def usage(self, root_name: str, path: str) -> dict:
        """Recursive child sizes: {root, path, children, truncated}."""

    @abc.abstractmethod
    async def delete_path(self, root_name: str, path: str,
                          recursive: bool) -> dict:
        """Delete a file/directory. Raises SidecarRefused with the reason
        on refusal (root delete, non-recursive dir, missing)."""


class RealSidecarClient(SidecarClient):
    def __init__(self, managed_connection):
        self._mc = managed_connection

    async def _ask(self, ask: str, *, seconds: int, **details) -> dict:
        command = question(ask, seconds=seconds, **details)
        said = await self._run(command, seconds)
        if said.get("closed"):
            # A part of it is for root alone: a container wrote it (Phase 190).
            try:
                by_root = await self._run(as_root(command), seconds)
            except SidecarError:
                by_root = None      # no sudo: what the login user sees counts
            # A network disk can give root less than the login user. An answer
            # that this user has is given up only for a complete one.
            if by_root and ("answer" not in said or (
                    "answer" in by_root and not by_root.get("closed"))):
                said = by_root
        if "refused" in said:
            raise SidecarRefused(said["refused"][:300])
        return said["answer"]

    async def _run(self, command: str, seconds: int) -> dict:
        try:
            code, out, err = await self._mc.run(command, timeout=seconds)
        except ConnectionError as exc:
            raise SidecarError(str(exc)) from exc
        try:
            said = json.loads(out)
            if "refused" in said or "answer" in said:
                return said
        except (ValueError, TypeError):
            pass
        last = (err.strip().splitlines() or [f"exit {code}"])[-1]
        raise SidecarError(f"{self._mc.host} gave no usable answer: {last[:200]}")

    async def recent_files(self, *, hours: float = 24, limit: int = 50) -> dict:
        return await self._ask("recent", seconds=30, hours=hours, limit=limit)

    async def metrics(self) -> dict:
        # nvidia-smi takes seconds on a machine that keeps no driver loaded.
        return await self._ask("metrics", seconds=20)

    async def programs(self) -> dict:
        return await self._ask("programs", seconds=20)

    async def disks(self) -> dict:
        return await self._ask("disks", seconds=20)

    async def metrics_stream(self) -> AsyncIterator[dict]:
        while True:
            yield await self.metrics()
            await asyncio.sleep(EVERY)

    # Metadata on a network disk is slow, and so is deleting a large tree.

    async def list_dir(self, root_name: str, path: str) -> dict:
        return await self._ask("list", seconds=30, root_name=root_name, path=path)

    async def files_below(self, root_name: str, path: str) -> dict:
        return await self._ask("tree", seconds=120, root_name=root_name, path=path)

    async def usage(self, root_name: str, path: str) -> dict:
        return await self._ask("usage", seconds=120, root_name=root_name, path=path)

    async def delete_path(self, root_name: str, path: str,
                          recursive: bool) -> dict:
        return await self._ask("delete", seconds=120, root_name=root_name, path=path,
                               recursive=recursive)


def _hours_ago(hours: float) -> str:
    """For the mock: "Recent files (last 24h)" showed files from July."""
    then = datetime.now(timezone.utc) - timedelta(hours=hours)
    return then.isoformat(timespec="seconds")


class MockSidecarClient(SidecarClient):
    """Canned sidecar for tests and mock mode.

    `unpersisted` starts with plausible fake files so the termination
    safety hook has something to intercept; `clear_unpersisted()` simulates
    a successful sync.
    """

    def __init__(self, unpersisted: list[dict] | None = None):
        self.unpersisted = unpersisted if unpersisted is not None else [
            {"path": "checkpoints/step-2000.safetensors",
             "size_bytes": 4_294_967_296, "modified": _hours_ago(1.2)},
            {"path": "outputs/samples/grid-final.png",
             "size_bytes": 8_912_896, "modified": _hours_ago(1.1)},
        ]
        self._tick = 0
        import copy
        self.tree = copy.deepcopy(self.DEMO_TREE)   # mutable per instance

    def clear_unpersisted(self) -> None:
        self.unpersisted = []

    async def recent_files(self, *, hours: float = 24, limit: int = 50) -> dict:
        files = [
            {"root": "ephemeral", "path": f["path"],
             "size_bytes": f["size_bytes"], "modified": f["modified"]}
            for f in self.unpersisted
        ] + [
            {"root": "persistent", "path": "transcripts/day1.srt",
             "size_bytes": 48_211, "modified": _hours_ago(2.5)},
            {"root": "persistent", "path": "cache/huggingface/blobs/a1b2c3",
             "size_bytes": 2_147_483_648, "modified": _hours_ago(3)},
        ]
        files.sort(key=lambda f: f["modified"], reverse=True)
        return {"files": files[:limit], "truncated": False, "hours": hours,
                "unreadable_folders": 0}

    async def unpersisted_files(self) -> dict:
        return {
            "root": "/workspace/ephemeral",
            "patterns": ["*.safetensors", "*.png"],
            "files": list(self.unpersisted),
        }

    async def programs(self) -> dict:
        return {"programs": [], "count": 0}

    async def disks(self) -> dict:
        return {"disks": [{"path": "/workspace/ephemeral",
                           "total_bytes": 1_400_000_000_000,
                           "free_bytes": 1_100_000_000_000}]}

    async def metrics(self) -> dict:
        # A gentle sine wave so the dashboard chart visibly moves.
        self._tick += 1
        wave = (math.sin(self._tick / 5) + 1) / 2
        return {
            "available": True,
            "gpus": [{
                "index": 0,
                "name": "Mock A10",
                "vram_used_mib": int(4096 + 14000 * wave),
                "vram_total_mib": 24564,
                "utilization_pct": int(25 + 70 * wave),
                "temperature_c": int(45 + 25 * wave),
            }],
        }

    async def metrics_stream(self) -> AsyncIterator[dict]:
        while True:
            yield await self.metrics()
            await asyncio.sleep(1.0)

    # -- file navigator (an in-memory tree: dict = dir, int = file size) -----------

    DEMO_TREE = {
        "persistent": {
            "manifold-data": {
                "research": {
                    "scrapes": {
                        "candidates-2026-raw.jsonl": 3_221_225_472,
                        "donors-dump.csv": 1_073_741_824,
                    },
                    "notes.md": 4_096,
                },
                "datasets": {"interviews": {"day1.wav": 412_000_000}},
                "models": {"llama-3-8b": {"model.safetensors": 16_060_000_000}},
                "outputs": {"transcripts": {"day1.srt": 48_211}},
                "cache": {"huggingface": {"blobs": {"a1b2c3": 2_147_483_648}}},
            },
        },
        "ephemeral": {
            "checkpoints": {"step-2000.safetensors": 4_294_967_296},
            "outputs": {"samples": {"grid-final.png": 8_912_896}},
        },
    }

    def _node(self, root_name: str, path: str):
        if root_name not in self.tree:
            raise SidecarRefused(f"unknown root '{root_name}'; "
                                 f"use ephemeral or persistent")
        node = self.tree[root_name]
        parts = [p for p in path.strip("/").split("/") if p and p != "."]
        if any(p == ".." for p in parts):
            raise SidecarRefused(f"path escapes the {root_name} root")
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                raise SidecarRefused(f"{root_name}:{path} not found")
            node = node[part]
        return node, parts

    @staticmethod
    def _tree_size(node) -> tuple[int, int]:
        if isinstance(node, int):
            return node, 1
        total = files = 0
        for child in node.values():
            size, count = MockSidecarClient._tree_size(child)
            total += size
            files += count
        return total, files

    async def list_dir(self, root_name: str, path: str) -> dict:
        node, _ = self._node(root_name, path)
        if isinstance(node, int):
            raise SidecarRefused(f"{root_name}:{path} is a file, not a directory")
        entries = [
            {"name": name, "is_dir": isinstance(child, dict),
             "size_bytes": None if isinstance(child, dict) else child,
             "modified": _hours_ago(3)}
            for name, child in node.items()
        ]
        entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
        return {"root": root_name, "path": path, "entries": entries}

    async def usage(self, root_name: str, path: str) -> dict:
        node, _ = self._node(root_name, path)
        if isinstance(node, int):
            raise SidecarRefused(f"{root_name}:{path} is not a directory")
        children = []
        for name, child in node.items():
            size, count = self._tree_size(child)
            children.append({"name": name, "is_dir": isinstance(child, dict),
                             "total_bytes": size, "file_count": count})
        children.sort(key=lambda c: c["total_bytes"], reverse=True)
        return {"root": root_name, "path": path, "children": children,
                "truncated": False}

    async def delete_path(self, root_name: str, path: str,
                          recursive: bool) -> dict:
        node, parts = self._node(root_name, path)
        if not parts:
            raise SidecarRefused("refusing to delete a filesystem root")
        if isinstance(node, dict) and not recursive:
            raise SidecarRefused(
                f"{path} is a directory; pass recursive=true to delete it "
                f"and everything inside")
        parent, _ = self._node(root_name, "/".join(parts[:-1]))
        del parent[parts[-1]]
        return {"deleted": f"{root_name}:{path}"}
