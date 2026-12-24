"""The local model library: the model you distilled or downloaded, on your own machine.

Phase 85 + Phase 121 upgrades:
- Pure name/path validation, Modelfile generation (now supporting optional
  `num_ctx`, `temperature`, and `system_prompt` while remaining backwards-
  compatible when called bare), and `ollama list` parsing.
- Resumable chunked `.partial` pulls (`PullManager`) from BOTH connected GPU
  instances (SFTP byte-offset resume, touching GPU idle activity every 32 MiB)
  AND HuggingFace Hub (HTTP Range resume, optional `HF_TOKEN` never logged),
  with SHA-256 verification, live progress tracking, cancel, and safe delete.

PATH CONFINEMENT IS THE JOB. Every file written or deleted in DATA_ROOT/models
is validated as a bare filename ending in `.gguf` and re-checked against the
resolved library root.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx

from .disk import disk_is_full, keep_room

logger = logging.getLogger("manifold.localmodels")

LIBRARY_DIRNAME = "models"
GGUF_SUFFIX = ".gguf"
DEFAULT_AGENT_NUM_CTX = 32768
TOUCH_EVERY_BYTES = 32 * 1024 * 1024

_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_OLLAMA_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_MODELFILE_UNSAFE = ("\n", "\r", '"')


def _why(exc: Exception) -> str:
    if disk_is_full(exc):
        return (f"stopped: {exc.strerror}. What has arrived is kept, as a "
                f".partial file in the library: free some space, then start "
                f"the same pull again and it goes on there.")
    return str(exc)


class LocalModelError(Exception):
    """A name, path, or parameter this module will not act on."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_pull_id() -> str:
    return f"pull_{uuid.uuid4().hex[:8]}"


def library_dir(data_root: Path) -> Path:
    """Where pulled models live. Created by the caller, not here."""
    return Path(data_root) / LIBRARY_DIRNAME


def validate_gguf_name(name: str) -> str:
    """Bare filename ending in .gguf (no directories or traversal)."""
    value = (name or "").strip()
    if not value:
        raise LocalModelError("name the .gguf file to pull")
    if not value.endswith(GGUF_SUFFIX):
        raise LocalModelError(
            f"'{value}' must end in {GGUF_SUFFIX}: this pulls the quantized "
            f"file that gguf-quantize wrote, not a model directory"
        )
    if not _FILENAME_RE.match(value):
        raise LocalModelError(
            f"'{value}' must be a bare filename of [A-Za-z0-9._-] with no "
            f"directories (the library path is built here, so a path is "
            f"never accepted from a caller)"
        )
    return value


def validate_hf_repo(repo: str) -> str:
    value = (repo or "").strip()
    if not _HF_REPO_RE.match(value) or ".." in value:
        raise LocalModelError(
            f"invalid HuggingFace repo {repo!r}: expected 'owner/repo'"
        )
    return value


def validate_hf_filename(filename: str) -> str:
    value = (filename or "").strip()
    if not value or value.startswith("/") or ".." in value or "\\" in value:
        raise LocalModelError(f"invalid HuggingFace filename {filename!r}")
    if not value.endswith(GGUF_SUFFIX):
        raise LocalModelError(f"HuggingFace filename '{value}' must end in {GGUF_SUFFIX}")
    # Allow subdirectory paths inside an HF repo (e.g. Q4_K_M/model.gguf),
    # validating each path component strictly.
    parts = value.split("/")
    for part in parts:
        if not _FILENAME_RE.match(part):
            raise LocalModelError(f"invalid path component {part!r} in HuggingFace filename")
    return value


def validate_sha256(digest: str | None) -> str | None:
    if digest is None or not str(digest).strip():
        return None
    norm = str(digest).strip().lower()
    if not _SHA256_RE.match(norm):
        raise LocalModelError("expected_sha256 must be a 64-character lowercase hex SHA-256 digest")
    return norm


def validate_ollama_name(name: str) -> str:
    """The name the model will answer to in Ollama, and in the brain picker."""
    value = (name or "").strip().lower()
    if not value:
        raise LocalModelError("name the model for Ollama, e.g. my-student")
    if ":" in value:
        raise LocalModelError(
            f"'{value}' must not carry a tag - Ollama adds :latest itself"
        )
    if not _OLLAMA_NAME_RE.match(value):
        raise LocalModelError(
            f"'{value}' must be 2-64 characters of lowercase [a-z0-9._-], "
            f"starting with a letter or digit"
        )
    return value


def default_ollama_name(gguf_name: str) -> str:
    stem = gguf_name[: -len(GGUF_SUFFIX)] if gguf_name.endswith(GGUF_SUFFIX) \
        else gguf_name
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-.")
    slug = slug[:64]
    return slug if len(slug) >= 2 else "student"


def destination(library: Path, name: str) -> Path:
    """Absolute path confined strictly to the model library directory."""
    root = Path(library).resolve()
    target = (root / validate_gguf_name(name)).resolve()
    if target.parent != root:
        raise LocalModelError(
            f"'{name}' resolves outside the model library ({root})"
        )
    return target


def partial_path(final: Path) -> Path:
    """In-flight download target; renamed atomically only once complete."""
    return final.with_name(final.name + ".partial")


def modelfile_text(
    gguf_path: Path,
    *,
    num_ctx: int | None = None,
    temperature: float | None = None,
    system_prompt: str | None = None,
) -> str:
    """Render an Ollama Modelfile.

    When called with only `gguf_path`, emits strictly `FROM "<path>"\\n` (no
    TEMPLATE or PARAMETER guesses). Passing `num_ctx` (e.g. 32768 for coding
    agents), `temperature`, or `system_prompt` appends validated directives.
    """
    path = str(gguf_path)
    if any(bad in path for bad in _MODELFILE_UNSAFE):
        raise LocalModelError(
            f"refusing to write a Modelfile for a path containing a quote or "
            f"newline: {path!r}"
        )
    lines = [f'FROM "{path}"']
    if num_ctx is not None:
        if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or not (512 <= num_ctx <= 1_048_576):
            raise LocalModelError("num_ctx must be an integer between 512 and 1048576")
        lines.append(f"PARAMETER num_ctx {num_ctx}")
    if temperature is not None:
        if (isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(float(temperature))
                or not (0.0 <= float(temperature) <= 2.0)):
            raise LocalModelError("temperature must be a finite number between 0.0 and 2.0")
        lines.append(f"PARAMETER temperature {float(temperature):g}")
    if system_prompt is not None:
        text = str(system_prompt)
        if '"""' in text or "\x00" in text:
            raise LocalModelError('system_prompt must not contain triple quotes (""") or NUL bytes')
        lines.append(f'SYSTEM """{text}"""')
    return "\n".join(lines) + "\n"


def install_argv(executable: str, name: str, modelfile: Path) -> list[str]:
    """argv for `ollama create`. Always a list, never a shell string."""
    return [executable, "create", name, "-f", str(modelfile)]


def parse_ollama_list(stdout: str) -> list[str]:
    names = []
    for line in (stdout or "").splitlines():
        token = line.strip().split()
        if not token:
            continue
        first = token[0]
        if first.upper() == "NAME" or "/" in first[:1]:
            continue
        names.append(first.split(":", 1)[0])
    return names


def is_installed(name: str, installed: list[str]) -> bool:
    return name.strip().lower() in {n.strip().lower() for n in installed}


def _hash_existing_file(path: Path) -> tuple[Any, int]:
    """Hash an existing partial file in chunks; returns (hasher, size)."""
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher, size


# -- Resumable pull manager (SFTP + HuggingFace Hub) --------------------------


@dataclass
class PullJob:
    pull_id: str
    name: str
    source: str                           # "sftp" | "huggingface"
    status: str = "running"               # "running" | "succeeded" | "failed" | "cancelled"
    bytes_done: int = 0
    total_bytes: int | None = None
    resumed_from_bytes: int = 0
    speed_mbps: float | None = None
    sha256: str | None = None
    path: str | None = None
    error: str | None = None
    started_at: str = field(default_factory=_utcnow)
    finished_at: str | None = None
    _started_mono: float = field(default_factory=time.monotonic, repr=False)
    _task: asyncio.Task | None = field(default=None, repr=False)

    def _update_speed(self) -> None:
        elapsed = time.monotonic() - self._started_mono
        transferred = max(0, self.bytes_done - self.resumed_from_bytes)
        if elapsed > 0.05 and transferred > 0:
            self.speed_mbps = round((transferred / (1024 * 1024)) / elapsed, 2)

    def to_dict(self) -> dict:
        return {
            "pull_id": self.pull_id,
            "name": self.name,
            "source": self.source,
            "status": self.status,
            "bytes_done": self.bytes_done,
            "total_bytes": self.total_bytes,
            "resumed_from_bytes": self.resumed_from_bytes,
            "speed_mbps": self.speed_mbps,
            "sha256": self.sha256,
            "path": self.path,
            "suggested_ollama_name": default_ollama_name(self.name),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class PullManager:
    """Tracks sync & background resumable model pulls and guards deletes."""

    def __init__(self, *, http_stream_fn: Callable[..., Any] | None = None):
        self._jobs: dict[str, PullJob] = {}
        self._http_stream_fn = http_stream_fn

    def list_pulls(self) -> list[dict]:
        return [j.to_dict() for j in reversed(list(self._jobs.values()))]

    def get_pull(self, pull_id: str) -> dict | None:
        job = self._jobs.get(pull_id)
        return job.to_dict() if job else None

    def is_pulling_name(self, name: str) -> bool:
        return any(
            j.name == name and j.status == "running"
            for j in self._jobs.values()
        )

    async def pull_sftp(
        self,
        *,
        name: str,
        final: Path,
        conn: Any,
        remote_path: str,
        total: int,
        instance_id: str,
        touch_activity: Callable[[str], None],
        expected_sha256: str | None = None,
        job: PullJob | None = None,
    ) -> dict:
        """Resumable chunked SFTP pull. Preserves `.partial` on transient drops
        so retrying resumes from the exact landed byte offset."""
        partial = partial_path(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        job = job or PullJob(
            pull_id=f"pull_{uuid.uuid4().hex[:8]}",
            name=name,
            source="sftp",
            total_bytes=total,
        )
        job.total_bytes = total
        self._jobs[job.pull_id] = job

        offset = 0
        hasher = hashlib.sha256()
        if partial.is_file():
            existing = partial.stat().st_size
            if 0 < existing <= total:
                hasher, offset = _hash_existing_file(partial)
                job.resumed_from_bytes = offset
                job.bytes_done = offset
            else:
                partial.unlink(missing_ok=True)

        next_touch = offset + TOUCH_EVERY_BYTES
        try:
            if offset < total:
                mode = "ab" if offset > 0 else "wb"
                with open(partial, mode) as handle:
                    async for chunk in conn.sftp_read(remote_path, offset=offset):
                        keep_room(partial.parent)
                        handle.write(chunk)
                        hasher.update(chunk)
                        job.bytes_done += len(chunk)
                        job._update_speed()
                        if job.bytes_done >= next_touch:
                            touch_activity(instance_id)
                            next_touch = job.bytes_done + TOUCH_EVERY_BYTES
            if job.bytes_done != total:
                raise LocalModelError(
                    f"pull is short: {job.bytes_done} of {total} bytes arrived "
                    f"(.partial kept for resume)"
                )
            digest = hasher.hexdigest()
            if expected_sha256 and digest != expected_sha256:
                partial.unlink(missing_ok=True)
                raise LocalModelError(
                    f"SHA-256 mismatch for {name}: expected {expected_sha256}, "
                    f"got {digest} (.partial discarded)"
                )
            partial.replace(final)
            touch_activity(instance_id)
            job.sha256 = digest
            job.path = str(final)
            job.status = "succeeded"
            job.finished_at = _utcnow()
            job._update_speed()
            return job.to_dict()
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.error = "cancelled by caller (.partial kept for resume)"
            job.finished_at = _utcnow()
            raise
        except Exception as exc:
            # Keep `.partial` on transient connection/short drops so a retry
            # resumes instead of re-transferring gigabytes.
            job.status = "failed"
            job.error = _why(exc)
            job.finished_at = _utcnow()
            raise

    async def pull_huggingface(
        self,
        *,
        name: str,
        final: Path,
        hf_repo: str,
        hf_filename: str,
        hf_token: str = "",
        expected_sha256: str | None = None,
        job: PullJob | None = None,
    ) -> dict:
        """Resumable HTTP Range pull directly from HuggingFace Hub.
        `hf_token` is passed only in the request header and never recorded."""
        partial = partial_path(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{hf_filename}"
        job = job or PullJob(
            pull_id=f"pull_{uuid.uuid4().hex[:8]}",
            name=name,
            source="huggingface",
        )
        self._jobs[job.pull_id] = job

        offset = 0
        hasher = hashlib.sha256()
        if partial.is_file():
            existing = partial.stat().st_size
            if existing > 0:
                hasher, offset = _hash_existing_file(partial)
                job.resumed_from_bytes = offset
                job.bytes_done = offset

        headers: dict[str, str] = {}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        try:
            if self._http_stream_fn is not None:
                status_code, total_bytes, chunks = await self._http_stream_fn(
                    url, headers=headers, offset=offset
                )
                if status_code == 200 and offset > 0:
                    # Server ignored Range: restart cleanly from byte 0.
                    offset = 0
                    job.resumed_from_bytes = 0
                    job.bytes_done = 0
                    hasher = hashlib.sha256()
                elif status_code not in (200, 206):
                    raise LocalModelError(f"HuggingFace returned HTTP {status_code}")
                job.total_bytes = total_bytes
                mode = "ab" if (status_code == 206 and offset > 0) else "wb"
                with open(partial, mode) as handle:
                    async for chunk in chunks:
                        keep_room(partial.parent)
                        handle.write(chunk)
                        hasher.update(chunk)
                        job.bytes_done += len(chunk)
                        job._update_speed()
            else:
                timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                    async with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code == 416 and offset > 0:
                            # Already complete at exact file size.
                            job.total_bytes = offset
                        elif resp.status_code == 200:
                            if offset > 0:
                                offset = 0
                                job.resumed_from_bytes = 0
                                job.bytes_done = 0
                                hasher = hashlib.sha256()
                            cl = resp.headers.get("content-length")
                            if cl and cl.isdigit():
                                job.total_bytes = int(cl)
                            with open(partial, "wb") as handle:
                                async for chunk in resp.aiter_bytes(262_144):
                                    keep_room(partial.parent)
                                    handle.write(chunk)
                                    hasher.update(chunk)
                                    job.bytes_done += len(chunk)
                                    job._update_speed()
                        elif resp.status_code == 206:
                            cr = resp.headers.get("content-range", "")
                            m = re.search(r"/(\d+)$", cr)
                            if m:
                                job.total_bytes = int(m.group(1))
                            with open(partial, "ab") as handle:
                                async for chunk in resp.aiter_bytes(262_144):
                                    keep_room(partial.parent)
                                    handle.write(chunk)
                                    hasher.update(chunk)
                                    job.bytes_done += len(chunk)
                                    job._update_speed()
                        else:
                            raise LocalModelError(
                                f"HuggingFace returned HTTP {resp.status_code} for {hf_repo}/{hf_filename}"
                            )

            if job.total_bytes is not None and job.bytes_done != job.total_bytes:
                raise LocalModelError(
                    f"pull is short: {job.bytes_done} of {job.total_bytes} bytes "
                    f"arrived (.partial kept for resume)"
                )
            digest = hasher.hexdigest()
            if expected_sha256 and digest != expected_sha256:
                partial.unlink(missing_ok=True)
                raise LocalModelError(
                    f"SHA-256 mismatch for {name}: expected {expected_sha256}, "
                    f"got {digest} (.partial discarded)"
                )
            partial.replace(final)
            job.sha256 = digest
            job.path = str(final)
            job.status = "succeeded"
            job.finished_at = _utcnow()
            job._update_speed()
            return job.to_dict()
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.error = "cancelled by caller (.partial kept for resume)"
            job.finished_at = _utcnow()
            raise
        except Exception as exc:
            job.status = "failed"
            job.error = _why(exc)
            job.finished_at = _utcnow()
            raise

    def start_background(self, job: PullJob, coro) -> dict:
        self._jobs[job.pull_id] = job

        async def _run():
            try:
                await coro
            except (asyncio.CancelledError, Exception):
                pass

        job._task = asyncio.create_task(_run())
        return job.to_dict()

    async def cancel_pull(self, pull_id: str, *, discard_partial: bool = False,
                          library: Path | None = None) -> dict:
        job = self._jobs.get(pull_id)
        if job is None:
            raise LocalModelError(f"pull job {pull_id} not found")
        if job._task is not None and not job._task.done():
            job._task.cancel()
            try:
                await job._task
            except (asyncio.CancelledError, Exception):
                pass
        if job.status == "running":
            job.status = "cancelled"
            job.finished_at = _utcnow()
        if discard_partial and library is not None:
            try:
                partial_path(destination(library, job.name)).unlink(missing_ok=True)
            except LocalModelError:
                pass
        return job.to_dict()

    def delete_local_model(self, library: Path, name: str) -> dict:
        """Delete a local GGUF and any leftover .partial strictly inside `library`."""
        valid = validate_gguf_name(name)
        if self.is_pulling_name(valid):
            raise LocalModelError(
                f"'{valid}' is currently being pulled; cancel the pull first"
            )
        final = destination(library, valid)
        partial = partial_path(final)
        existed = final.exists() or partial.exists()
        if not existed:
            raise FileNotFoundError(f"'{valid}' is not in the local model library")
        removed_bytes = 0
        if final.exists():
            removed_bytes += final.stat().st_size
            final.unlink()
        if partial.exists():
            removed_bytes += partial.stat().st_size
            partial.unlink()
        return {"deleted": valid, "freed_bytes": removed_bytes}
