"""The local model library: the model you distilled or downloaded, on your own machine.

Phase 85 + Phase 121 upgrades:
- Pure name/path validation, Modelfile generation (now supporting optional
  `num_ctx`, `temperature`, and `system_prompt` while remaining backwards-
  compatible when called bare), and `ollama list` parsing.
- Resumable chunked `.partial` pulls (`PullManager`) from BOTH connected GPU
  instances (SFTP byte-offset resume, touching GPU idle activity every 32 MiB)
  AND HuggingFace Hub (HTTP Range resume, optional `HF_TOKEN` never logged),
  with SHA-256 verification, live progress tracking, cancel, and safe delete.
- Phase 162: a pull that succeeded has the right file. One pull at a time
  writes a model; one that goes on first makes sure that the file is still the
  same; the Hub's own SHA-256 is compared.
- Phase 623: a filesystem's storage is a third source, for a model whose
  machine has ended.
- Phase 582: a note beside each .partial says where the rest of it is, so that
  a pull goes on after Manifold was closed (`recall`), and never on top of
  another file that has the same name.

PATH CONFINEMENT IS THE JOB. Every file written or deleted in DATA_ROOT/models
is validated as a bare filename ending in `.gguf` and re-checked against the
resolved library root.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import struct
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncContextManager, AsyncIterator, BinaryIO, Callable

import httpx

from .connections import CommandTimeout
from .disk import disk_is_full, hash_file, keep_room, replace_file
from .hub_links import hub_path
from .storage import StorageClient
from .storage_transfer import Download
from .uploads import UploadRefused, sha256_there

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


CANCELLED = "cancelled by caller (.partial kept for resume)"


class LocalModelError(Exception):
    """A name, path, or parameter this module will not act on, or a pull that
    did not work. `status` is what a pull's route answers."""

    status = 502


class AlreadyPulling(LocalModelError):
    status = 409


class PullCancelled(LocalModelError):
    status = 409


class NoRoom(LocalModelError):
    status = 507


# Opens the file to copy, given how many bytes of it are here already and their
# SHA-256: (where it goes on, its size, its SHA-256, its chunks from there).
# Size and SHA-256 are None when the source does not say.
Source = Callable[[int, str], AsyncContextManager[
    tuple[int, int | None, str | None, AsyncIterator[bytes]]]]


async def nothing() -> AsyncIterator[bytes]:
    return
    yield b""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_pull_id() -> str:
    return f"pull_{uuid.uuid4().hex[:8]}"


def memory_gb() -> float | None:
    """This computer's memory, in the unit the Hub's sizes have (10^9 bytes).
    None where Python cannot tell (Windows)."""
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9, 1)
    except (AttributeError, ValueError, OSError):
        return None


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


def hub_address(text: str) -> tuple[str, str | None]:
    """(repo, file) from `owner/repo` or from a link copied on the Hub. The
    file is None unless the link is one to a file."""
    parts = hub_path(text)
    if parts is None:
        return validate_hf_repo(text), None
    owner, repo, kind, branch, *path = parts + [""] * 4
    repo = validate_hf_repo(f"{owner}/{repo}")
    if kind not in ("blob", "resolve"):
        return repo, None
    if branch != "main":
        raise LocalModelError(
            f"the link names the branch {branch!r}, and only files of the "
            f"branch main are pulled")
    return repo, validate_hf_filename("/".join(path).rstrip("/"))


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


_GGUF_NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
                 10: "Q", 11: "q", 12: "d"}


def gguf_facts(path: Path) -> dict:
    """What a GGUF file says about its model before the tokenizer begins:
    {"general.architecture": "nomic-bert", "nomic-bert.pooling_type": 1, ...}.
    Lists are left out. Empty for a file that cannot be read as GGUF."""
    try:
        with path.open("rb") as file:
            return facts_in(file)
    except OSError:
        logger.debug("%s not read", path, exc_info=True)
        return {}


def chat_template(path: Path) -> str | None:
    """The chat template in a GGUF file. It stands behind the lists of the tokenizer,
    which take a moment to read, so only whoever needs it asks."""
    try:
        with path.open("rb") as file:
            said = facts_in(file, tokenizer=True).get("tokenizer.chat_template")
    except OSError:
        logger.debug("%s not read", path, exc_info=True)
        return None
    return said if isinstance(said, str) and said else None


def facts_in(file: BinaryIO, tokenizer: bool = False) -> dict:
    """The same for the beginning of a file that is elsewhere."""
    facts: dict = {}

    def number(form: str):
        size = struct.calcsize("<" + form)
        return struct.unpack("<" + form, file.read(size))[0]

    def text() -> str:
        length = number("Q")
        if length > 1_000_000:
            raise ValueError("not a GGUF header")
        return file.read(length).decode("utf-8", "replace")

    def value(kind: int):
        return text() if kind == 8 else number(_GGUF_NUMBERS[kind])

    try:
        if file.read(4) != b"GGUF" or number("I") < 2:
            return {}
        number("Q")                                         # how many tensors
        for _ in range(min(number("Q"), 10_000)):
            key, kind = text(), number("I")
            if key.startswith("tokenizer.") and not tokenizer:
                break                                       # lists of 100,000 words
            if kind == 9:
                of = number("I")
                for _ in range(min(number("Q"), 1_000_000)):
                    value(of)
            else:
                facts[key] = value(kind)
    except (OSError, ValueError, KeyError, struct.error):
        logger.debug("GGUF header not read", exc_info=True)
    return facts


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


def note_path(final: Path) -> Path:
    """Beside the .partial: where the rest of it is (Phase 582)."""
    return final.with_name(final.name + ".partial.json")


def read_note(final: Path) -> dict:
    try:
        note = json.loads(note_path(final).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}               # none, or of an older Manifold
    return note if isinstance(note, dict) else {}


def drop_partial(final: Path) -> int:
    """Delete what had arrived. How many bytes that were."""
    partial = partial_path(final)
    size = partial.stat().st_size if partial.exists() else 0
    partial.unlink(missing_ok=True)
    note_path(final).unlink(missing_ok=True)
    return size


def keep_earlier(final: Path, new: Path, digest: str) -> str | None:
    """Give a model that is here a name of its own when `new` is about to take
    its place, and return that name. None when nothing is there, or the same
    file. Whoever trains a model again gives it the same name, and the earlier
    one may be on no other disk any more (Phase 301)."""
    if not final.exists():
        return None
    if (final.stat().st_size == new.stat().st_size
            and hash_file(final)[0].hexdigest() == digest):
        return None
    kept = final.with_name(
        f"{final.stem}-before-{datetime.now():%Y%m%d-%H%M%S}{final.suffix}")
    final.rename(kept)
    return kept.name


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


# -- Resumable pull manager (SFTP + HuggingFace Hub) --------------------------


@dataclass
class PullJob:
    pull_id: str
    name: str
    source: str | None                    # "sftp" | "huggingface" | "storage" | None: not known
    status: str = "running"               # "running" | "succeeded" | "failed" | "cancelled"
                                          # | "unfinished": of an earlier Manifold
    bytes_done: int = 0
    total_bytes: int | None = None
    resumed_from_bytes: int = 0
    speed_mbps: float | None = None
    sha256: str | None = None
    path: str | None = None
    earlier_kept_as: str | None = None    # the model that had this name until now
    error: str | None = None
    started_at: str = field(default_factory=_utcnow)
    finished_at: str | None = None
    # Where it comes from: hf_repo and hf_filename, instance_id, or filesystem.
    origin: dict = field(default_factory=dict)
    # What the storage calls this version of the file.
    mark: str | None = None
    _final: Path | None = field(default=None, repr=False)
    _started_mono: float = field(default_factory=time.monotonic, repr=False)
    _task: asyncio.Task | None = field(default=None, repr=False)

    def _update_speed(self) -> None:
        elapsed = time.monotonic() - self._started_mono
        transferred = max(0, self.bytes_done - self.resumed_from_bytes)
        if elapsed > 0.05 and transferred > 0:
            self.speed_mbps = round((transferred / (1024 * 1024)) / elapsed, 2)

    def stop(self, status: str, error: str) -> None:
        """The first word on how it ended is the one that stays."""
        if self.status == "running":
            self.status, self.error, self.finished_at = status, error, _utcnow()

    def kept_bytes(self) -> int | None:
        """What has arrived of a pull that is not going on, if it is still
        there. The same pull goes on from it."""
        if self.status in ("running", "succeeded") or self._final is None:
            return None
        try:
            return partial_path(self._final).stat().st_size
        except OSError:
            return None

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
            "earlier_kept_as": self.earlier_kept_as,
            "suggested_ollama_name": default_ollama_name(self.name),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "kept_bytes": self.kept_bytes(),
            "hf_repo": self.origin.get("hf_repo"),
            "hf_filename": self.origin.get("hf_filename"),
            "instance_id": self.origin.get("instance_id"),
            "filesystem": self.origin.get("filesystem"),
        }


def _still_wanted(job: PullJob) -> None:
    if job.status != "running":
        raise PullCancelled(CANCELLED)


def _why(exc: Exception, job: PullJob) -> str:
    if not disk_is_full(exc):
        return str(exc) or type(exc).__name__       # a timeout has no words
    if not job.bytes_done:
        return f"not started: {exc.strerror}. Free some space, then start it again."
    return (f"stopped: {exc.strerror}. What has arrived is kept, as a .partial "
            f"file in the library: free some space, then start the same pull "
            f"again and it goes on there.")


class PullManager:
    """Tracks sync & background resumable model pulls and guards deletes."""

    def __init__(self) -> None:
        self._jobs: dict[str, PullJob] = {}
        self.http_transport: httpx.AsyncBaseTransport | None = None     # for tests

    def list_pulls(self) -> list[dict]:
        return [j.to_dict() for j in reversed(list(self._jobs.values()))]

    def recall(self, library: Path) -> None:
        """Take in what lies in the library of pulls that this Manifold knows
        nothing about: it was closed, or ended, while they ran. Gigabytes lay
        there and no page said so (Phase 582)."""
        for job in [j for j in self._jobs.values()
                    if j.status == "unfinished" and j.kept_bytes() is None]:
            del self._jobs[job.pull_id]             # deleted by hand
        known = {j.name.casefold() for j in self._jobs.values()
                 if j._final or j.status == "running"}
        for partial in sorted(library.glob("*" + GGUF_SUFFIX + ".partial")):
            final = partial.with_name(partial.name.removesuffix(".partial"))
            if final.name.casefold() in known or not _FILENAME_RE.match(final.name):
                continue
            note = read_note(final)
            job = PullJob(
                pull_id=new_pull_id(), name=final.name, source=note.get("source"),
                status="unfinished", total_bytes=note.get("total_bytes"),
                origin=note.get("origin") or {}, _final=final)
            job.started_at = note.get("started_at")
            job.bytes_done = job.kept_bytes() or 0
            self._jobs[job.pull_id] = job

    def get_pull(self, pull_id: str) -> dict | None:
        job = self._jobs.get(pull_id)
        return job.to_dict() if job else None

    def running(self, name: str) -> PullJob | None:
        """The pull that is writing this model now. In any case of its
        letters: on a Mac M.gguf and m.gguf are one file."""
        return next((j for j in self._jobs.values() if j.status == "running"
                     and j.name.casefold() == name.casefold()), None)

    def is_pulling_name(self, name: str) -> bool:
        return self.running(name) is not None

    def _begin(self, job: PullJob) -> None:
        """One pull at a time writes a model. Two of them mixed up one
        .partial, and the first still found its checksum right, because that
        is of the bytes that came and not of the file (Phase 162)."""
        other = self.running(job.name)
        if other is not None and other is not job:
            raise AlreadyPulling(
                f"'{job.name}' is being copied to this computer already "
                f"({other.pull_id}). Wait for it, or cancel it first.")
        for old in [j for j in self._jobs.values() if j.status == "unfinished"
                    and j.name.casefold() == job.name.casefold()]:
            del self._jobs[old.pull_id]             # this is what goes on with it
        self._jobs[job.pull_id] = job

    def _take_note(self, job: PullJob, expected_sha256: str | None) -> None:
        """Best effort: without it a pull that breaks off is still shown, but
        somebody has to say again where the rest is."""
        try:
            replace_file(note_path(job._final), json.dumps({
                "source": job.source, "origin": job.origin, "mark": job.mark,
                "total_bytes": job.total_bytes, "expected_sha256": expected_sha256,
                "started_at": job.started_at}))
        except OSError as exc:
            logger.warning("could not note where %s comes from: %s", job.name, exc)

    async def _pull(self, job: PullJob, final: Path, source: Source, *,
                    expected_sha256: str | None = None,
                    progress: Callable[[int], None] = lambda done: None) -> dict:
        """Copy one file to `final`, going on where an earlier try stopped.
        What has arrived stays as `.partial` when it breaks off, and the file
        gets its name when it is whole."""
        self._begin(job)
        job._final = final
        partial = partial_path(final)
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            note = read_note(final)
            if note.get("origin") == job.origin:
                expected_sha256 = expected_sha256 or note.get("expected_sha256")
            elif note and job.source == "huggingface":
                drop_partial(final)         # of another file with that name
            hasher, there = await asyncio.to_thread(hash_file, partial)
            async with source(there, hasher.hexdigest()) as (start, total, sha256, chunks):
                if total is not None and start > total:
                    drop_partial(final)
                    raise LocalModelError(
                        f"what had arrived of {job.name} was longer than the "
                        f"file, so it was deleted. Start the pull again.")
                if not start:
                    hasher = hashlib.sha256()
                job.resumed_from_bytes = job.bytes_done = start
                job.total_bytes = total
                if total is not None:
                    keep_room(partial.parent, total - there)
                self._take_note(job, expected_sha256)
                progress(start)
                with open(partial, "ab" if start else "wb") as handle:
                    async for chunk in chunks:
                        _still_wanted(job)
                        keep_room(partial.parent)
                        handle.write(chunk)
                        handle.flush()      # nothing of it comes after a cancel
                        hasher.update(chunk)
                        job.bytes_done += len(chunk)
                        job._update_speed()
                        progress(job.bytes_done)
            _still_wanted(job)
            size = partial.stat().st_size
            if size != (job.bytes_done if total is None else total):
                raise LocalModelError(
                    f"pull is short: {size} of {total} bytes arrived "
                    f"(.partial kept for resume)")
            digest = hasher.hexdigest()
            for right in (expected_sha256, sha256):
                if right and digest != right:
                    drop_partial(final)
                    raise LocalModelError(
                        f"SHA-256 mismatch for {job.name}: expected {right}, "
                        f"got {digest} (.partial discarded)")
            job.earlier_kept_as = await asyncio.to_thread(
                keep_earlier, final, partial, digest)
            partial.replace(final)
            note_path(final).unlink(missing_ok=True)
            job.sha256 = digest
            job.path = str(final)
            job.status = "succeeded"
            job.finished_at = _utcnow()
            job._update_speed()
            return job.to_dict()
        except asyncio.CancelledError:
            job.stop("cancelled", CANCELLED)
            raise
        except Exception as exc:
            job.stop("failed", _why(exc, job))
            if disk_is_full(exc):
                raise NoRoom(job.error) from exc
            raise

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
        """From a machine, over its SSH connection."""
        job = job or PullJob(pull_id=new_pull_id(), name=name, source="sftp",
                             total_bytes=total)
        job.origin = {"instance_id": instance_id}
        next_touch = 0

        def progress(done: int) -> None:
            nonlocal next_touch
            if done >= next_touch:
                touch_activity(instance_id)
                next_touch = done + TOUCH_EVERY_BYTES

        @contextlib.asynccontextmanager
        async def source(there: int, digest: str):
            start = there if there <= total else 0
            if start:
                # The model may have been made again since, under its old name.
                touch_activity(instance_id)
                try:
                    if await sha256_there(conn, remote_path, start) != digest:
                        start = 0
                except (UploadRefused, CommandTimeout) as exc:
                    raise LocalModelError(
                        f"could not compare what has arrived with the file on "
                        f"the instance ({exc}). It is kept; try again.") from exc
            yield (start, total, None,
                   conn.sftp_read(remote_path, offset=start, or_root=True)
                   if start < total else nothing())

        res = await self._pull(
            job, final, source, expected_sha256=expected_sha256, progress=progress)
        touch_activity(instance_id)
        return res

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
        """From the HuggingFace Hub. `hf_token` is passed only in the request
        header and never recorded."""
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{hf_filename}"
        job = job or PullJob(pull_id=new_pull_id(), name=name, source="huggingface")
        job.origin = {"hf_repo": hf_repo, "hf_filename": hf_filename}

        @contextlib.asynccontextmanager
        async def source(there: int, digest: str):
            headers = {"Accept-Encoding": "identity"}
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
            if there:
                headers["Range"] = f"bytes={there}-"
            timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
            async with (httpx.AsyncClient(timeout=timeout, follow_redirects=True,
                                          transport=self.http_transport) as client,
                        client.stream("GET", url, headers=headers) as resp):
                # The Hub names a large file's size and SHA-256 in the
                # redirect to where it is kept.
                said: dict[str, str] = {}
                for hop in (*resp.history, resp):
                    said.update(hop.headers)
                sha256 = said.get("x-linked-etag", "").strip('"').lower()
                total = said.get("x-linked-size", "")
                if resp.status_code == 200:         # all of it, asked or not
                    start, total = 0, total or resp.headers.get("content-length", "")
                elif resp.status_code == 206:
                    start = there
                    total = total or resp.headers.get("content-range", "").rpartition("/")[2]
                elif resp.status_code == 416 and there:     # nothing is left
                    start, total = there, total or str(there)
                else:
                    raise LocalModelError(
                        f"HuggingFace returned HTTP {resp.status_code} for "
                        f"{hf_repo}/{hf_filename}"
                        + (": there is no such file" if resp.status_code == 404
                           else ""))
                yield (start, int(total) if total.isdigit() else None,
                       sha256 if _SHA256_RE.match(sha256) else None,
                       nothing() if resp.status_code == 416 else resp.aiter_bytes())

        return await self._pull(job, final, source, expected_sha256=expected_sha256)

    async def pull_storage(
        self,
        *,
        name: str,
        final: Path,
        storage: StorageClient,
        filesystem: str,
        key: str,
        expected_sha256: str | None = None,
        job: PullJob | None = None,
    ) -> dict:
        """From a filesystem, while no machine runs that has it."""
        job = job or PullJob(pull_id=new_pull_id(), name=name, source="storage")
        job.origin = {"filesystem": filesystem}

        @contextlib.asynccontextmanager
        async def source(there: int, digest: str):
            note = read_note(final)
            try:
                file = await asyncio.to_thread(Download, storage, key)
            except KeyError:
                raise LocalModelError(f"{key} is not on {filesystem} any more") from None
            try:
                # The storage tells no checksum of a part. What has arrived counts when
                # it came from this version of the file.
                start = there if (note.get("origin"), note.get("mark")) == (
                    job.origin, file.mark) else 0
                file.go_on(start)
                job.mark = file.mark
                yield start, file.total, None, file.pieces()
            finally:
                file.close()

        return await self._pull(job, final, source, expected_sha256=expected_sha256)

    def start_background(self, job: PullJob, coro) -> dict:
        try:
            self._begin(job)
        except LocalModelError:
            coro.close()
            raise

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
        # One without a task of its own runs in the request that waits for it,
        # and stops before it writes again (_still_wanted).
        job.stop("cancelled", CANCELLED)
        if discard_partial and library is not None:
            try:
                drop_partial(destination(library, job.name))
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
        removed_bytes += drop_partial(final)
        return {"deleted": valid, "freed_bytes": removed_bytes}
