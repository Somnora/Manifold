"""Managed local workstation inference runners: Apple Silicon MLX & llama-server (Phase 121).

Runs open-weight models directly on the user's own Mac / Linux workstation,
strictly bound to 127.0.0.1 (never exposed off-loopback), supervised by the
Manifold backend and automatically registered into BrainRegistry + the /v1
Universal Gateway.

Supported managed engines:
- `mlx`: Apple Silicon `mlx_lm.server` (`mlx-lm` Python package or CLI binary)
- `llamacpp`: `llama-server` from llama.cpp (serving a GGUF in DATA_ROOT/models
  or a HuggingFace `-hf org/repo:quant` spec with `--jinja`, flash-attn, and
  configurable `--ctx-size` / KV cache quantization)

Security & lifecycle invariants:
- ALWAYS binds `--host 127.0.0.1` (hardcoded; never caller-configurable).
- Local GGUF paths are confined strictly inside `library_dir` (`DATA_ROOT/models`)
  via `localmodels.destination()`; arbitrary filesystem paths are refused.
- HF repo specs / MLX model ids are validated against a strict allowlist regex
  (no shell strings; every subprocess runs via `create_subprocess_exec` argv).
- Clean shutdown (`stop_all()` on FastAPI lifespan exit): SIGTERM -> grace ->
  SIGKILL -> `await proc.wait()`. A crash cannot do that: what ran is in the table
  `local_runners`, and the next start ends what is left of it (`recall`, Phase 583).
- A model has the same name after each start (`stable_id`), so an agent session or
  an alias that uses it goes on once it runs again.
- Subprocess spawning and binary detection are injectable so tests run 100%
  without MLX, llama.cpp, or real models installed.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx

from . import localmodels
from .brains import which_with_fallback
from .config import for_programs
from .data_safety import describe_size
from .disk import keep_room
from .hf_lookup import THINKING_SWITCH, gguf_of_tag, least_download_gb, split_model_ref
from .hub_links import not_a_name

try:
    import fcntl
except ImportError:                     # Windows
    fcntl = None

logger = logging.getLogger("manifold.local_runners")

SUPPORTED_ENGINES = ("mlx", "llamacpp")
PORT_RANGE_START = 18100
PORT_RANGE_END = 18999
LOG_TAIL_LINES = 200
STOP_GRACE_SECONDS = 5.0
# How long a start waits to hear how large a model is. Without an answer it goes
# on: there may be no network, and the model may be on this computer already.
SIZE_SECONDS = 15.0

# Model identifiers accepted for MLX repos or llama-server `-hf` specs.
# Rejects leading dashes (option injection), spaces, quotes, and traversal.
_MODEL_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{1,199}$")
# "0.20.258.460 E gguf_init_from_reader: failed to read key-value pairs"
_LLAMA_ERROR_RE = re.compile(r"^[\d.]+ E +(.+)$")
_CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")


class LocalRunnerError(Exception):
    """Actionable refusal or lifecycle failure for a local runner."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")


def detect_mlx_command(
    *,
    which: Callable[[str], str | None] = which_with_fallback,
    apple_silicon: bool | None = None,
    module_probe: Callable[[], bool] | None = None,
) -> list[str] | None:
    """Return the argv prefix to launch `mlx_lm.server`, or None if unavailable."""
    is_as = is_apple_silicon() if apple_silicon is None else apple_silicon
    if not is_as:
        return None
    cli = which("mlx_lm.server")
    if cli:
        return [cli]
    if module_probe is not None:
        return [sys.executable, "-m", "mlx_lm.server"] if module_probe() else None
    try:
        import importlib.util
        if importlib.util.find_spec("mlx_lm") is not None:
            return [sys.executable, "-m", "mlx_lm.server"]
    except Exception:
        pass
    return None


def detect_llamacpp_command(
    *, which: Callable[[str], str | None] = which_with_fallback
) -> list[str] | None:
    """Return `[path/to/llama-server]`, or None if not installed."""
    cli = which("llama-server")
    return [cli] if cli else None


def validate_model_spec(model: str) -> str:
    val = (model or "").strip()
    if link := not_a_name(val):
        raise LocalRunnerError(422, f"{val!r} {link}")
    if not val or ".." in val or not _MODEL_REF_RE.match(val):
        raise LocalRunnerError(
            422,
            f"invalid model identifier {model!r}: expected a HuggingFace repo "
            f"id (e.g. mlx-community/Qwen3.5-9B-MLX-4bit) or a bare .gguf filename "
            f"in the local model library",
        )
    return val


# How long an answer may be when a request does not say. The server's own number
# is 512, thinking included, and it ends there without an error. The other
# engines we start go on until the model is done (Phase 342).
MLX_MAX_TOKENS = 16384

# How it picks each word, when a request does not say. The server's own number
# is temperature 0, always the likeliest one, and with that a small model that
# thinks goes round in circles: 9 of 24 simple questions got no answer, and 2
# with these numbers, which are llama-server's own (Phase 369).
MLX_SAMPLING = ("--temp", "0.8", "--top-p", "0.95", "--top-k", "40", "--min-p", "0.05")

# It keeps the last ten states of a conversation, each one whole: 10 to 50 GB
# for a long agent session. It drops the older ones above this. Since 0.31.
MLX_CACHE_LIMIT = "--prompt-cache-bytes"

# A model that thinks before it answers takes minutes for that on a laptop. Most
# can be told not to, by a switch in their chat template (Phase 669).
NO_THINKING = {"llamacpp": ["--reasoning", "off"],
               "mlx": ["--chat-template-args", json.dumps({THINKING_SWITCH: False})]}

# What the MLX server says when it can never answer again. It goes on running.
_MLX_IS_DEAD = "generation thread died:"


def build_mlx_argv(
    cmd_prefix: list[str],
    *,
    model: str,
    port: int,
    max_tokens: int | None = None,
    memory_gb: float | None = None,
    no_thinking: bool = False,
) -> list[str]:
    """Build strictly loopback-only argv for `mlx_lm.server`. A quarter of the
    computer's memory is for what it keeps of earlier requests."""
    if max_tokens is None:
        max_tokens = MLX_MAX_TOKENS
    validate_model_spec(model)
    if not (1024 <= int(port) <= 65535):
        raise LocalRunnerError(422, f"port must be between 1024 and 65535, got {port}")
    argv = [
        *cmd_prefix,
        "--model", model,
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        *MLX_SAMPLING,
    ]
    if memory_gb:
        argv += [MLX_CACHE_LIMIT, str(int(memory_gb / 4 * 1e9))]
    if no_thinking:
        argv += NO_THINKING["mlx"]
    if not (64 <= int(max_tokens) <= 262144):
        raise LocalRunnerError(422, "max_tokens must be between 64 and 262144")
    return [*argv, "--max-tokens", str(int(max_tokens))]


# The longest text for an embedding, in tokens. llama.cpp reads it in one piece and
# keeps memory for that: 1 GB for Qwen3-Embedding-8B.
LONGEST_EMBEDDED = 4096


def _said_by(model: str, library_dir: Path, what: str):
    """One fact from the header of a file in the library; None for a repo."""
    if "/" in model:
        return None
    facts = localmodels.gguf_facts(library_dir / model)
    return facts.get(f"{facts.get('general.architecture')}.{what}")


def gives_embeddings(model: str, library_dir: Path) -> bool:
    """Whether llama-server has to be told that this model gives embeddings
    (Phase 399). A file in the library says it: it names how the vectors of the
    words become one (4 is a reranker's way). Of a repo we know only the name."""
    if "/" in model:
        return "embed" in model.lower() and "rerank" not in model.lower()
    return _said_by(model, library_dir, "pooling_type") in (1, 2, 3)


def build_llamacpp_argv(
    cmd_prefix: list[str],
    *,
    model: str,
    library_dir: Path,
    port: int,
    ctx_size: int = 32768,
    n_gpu_layers: int = 999,
    parallel: int = 1,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    flash_attn: bool = True,
    no_thinking: bool = False,
) -> tuple[list[str], str]:
    """Build strictly loopback-only argv for `llama-server`.

    Returns `(argv, display_model_name)`.
    - A bare `.gguf` filename resolves strictly inside `library_dir` via
      `localmodels.destination()` (refuses traversal or missing file).
    - A HuggingFace spec (`org/repo` or `org/repo:Q4_K_M`) passes `-hf <spec>`.
    """
    if not (1024 <= int(port) <= 65535):
        raise LocalRunnerError(422, f"port must be between 1024 and 65535, got {port}")
    if not (512 <= int(ctx_size) <= 1_048_576):
        raise LocalRunnerError(422, "ctx_size must be between 512 and 1048576")
    if not (0 <= int(n_gpu_layers) <= 9999):
        raise LocalRunnerError(422, "n_gpu_layers must be between 0 and 9999")
    if not (1 <= int(parallel) <= 64):
        raise LocalRunnerError(422, "parallel must be between 1 and 64")
    if cache_type_k not in _CACHE_TYPES or cache_type_v not in _CACHE_TYPES:
        raise LocalRunnerError(
            422, f"KV cache type must be one of: {', '.join(_CACHE_TYPES)}"
        )

    raw = (model or "").strip()
    if raw.endswith(localmodels.GGUF_SUFFIX) and "/" not in raw:
        try:
            path = localmodels.destination(library_dir, raw)
        except localmodels.LocalModelError as exc:
            raise LocalRunnerError(422, str(exc)) from exc
        if not path.is_file():
            raise LocalRunnerError(
                404,
                f"{raw} is not in the local library ({library_dir}). Pull it first.",
            )
        model_args = ["-m", str(path), "--alias", raw]
        served_name = raw
    else:
        spec = validate_model_spec(raw)
        if "/" not in spec:
            raise LocalRunnerError(
                422,
                f"llama-server model must be a .gguf filename in the local "
                f"library or a HuggingFace repo spec (org/repo[:quant]), got {raw!r}",
            )
        model_args = ["-hf", spec]
        served_name = spec

    argv = [
        *cmd_prefix,
        *model_args,
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--ctx-size", str(int(ctx_size)),
        "--jinja",
        "-ngl", str(int(n_gpu_layers)),
        "--parallel", str(int(parallel)),
        "--cache-type-k", cache_type_k,
        "--cache-type-v", cache_type_v,
    ]
    if flash_attn:
        argv.extend(["--flash-attn", "on"])
    if no_thinking:
        argv.extend(NO_THINKING["llamacpp"])
    if gives_embeddings(raw, library_dir):
        longest = str(min(int(ctx_size) // int(parallel), LONGEST_EMBEDDED))
        argv.extend(["--embeddings", "--batch-size", longest, "--ubatch-size", longest])
    return argv, served_name


# What an older program says to one of NO_THINKING.
_NOT_KNOWN_RE = re.compile(
    r"(?:invalid argument|unrecognized arguments):.*(?:--reasoning|--chat-template-args)")


def why_it_failed(lines: Iterable[str]) -> str | None:
    """The line of a server's output that says why it ended. llama-server
    marks its errors with an E, and the first one is the cause; Python says it
    last."""
    said = [line.strip() for line in lines if line.strip()]
    for line in said:
        if _MLX_IS_DEAD in line:
            why = line.split(_MLX_IS_DEAD, 1)[1].strip()
            if "Insufficient Memory" in why:
                why = ("The Mac's memory for the GPU was full. Take a smaller model, "
                       f"or send it fewer requests at once. ({why})")
            return why
        if _NOT_KNOWN_RE.search(line):
            return ("This version of the program cannot be told to answer without "
                    f"thinking first. Update it, or start the model without that. ({line})")
    marked = [m.group(1) for line in said if (m := _LLAMA_ERROR_RE.match(line))]
    errors = [line for line in said if "error" in line.lower()]
    why = marked[0] if marked else (errors or said or [None])[-1]
    if why and "(401)" in why:
        why += " Hugging Face also answers this when there is no such repository."
    return why


def downloads_folder(engine: str, env: dict[str, str]) -> Path:
    """Where this program keeps what it brings from Hugging Face. Both go by the
    same variables; llama-server has one more, before the others."""
    whole = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
    for name in ("LLAMA_CACHE", *whole) if engine == "llamacpp" else whole:
        if env.get(name):
            return Path(env[name]).expanduser()
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]).expanduser() / "hub"
    cache = env.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "huggingface" / "hub"


def already_here(folder: Path, repo: str, names: Iterable[str] | None,
                 since: float | None = None) -> int:
    """How many bytes of these files of a repo are in that folder; without names,
    of its weights. What is there in part counts when the download goes on with it.
    huggingface_hub 2.9 does not: it begins anew, in a file "<blob>.<8 letters>.incomplete".
    Such a file counts only for the download that began at `since`."""
    ours = folder / f"models--{repo.replace('/', '--')}"
    sizes: dict[str, int] = {}
    linked = set()
    for path in ours.glob("snapshots/*/**/*"):
        name = "/".join(path.relative_to(ours).parts[2:])
        if path.is_symlink():
            linked.add(Path(os.readlink(path)).name)
        wanted = name.endswith(".safetensors") if names is None else name in names
        if wanted and path.is_file():
            sizes[name] = path.stat().st_size
    total = sum(sizes.values())
    for path in ours.glob("blobs/*"):
        if path.suffix in (".incomplete", ".downloadInProgress"):
            now = path.stat()
            if "." not in path.stem or (since is not None and now.st_mtime >= since):
                total += now.st_size
        elif names is not None and path.name not in linked and path.is_file():
            total += path.stat().st_size    # llama-server links its files at the end
    return total


def drop_what_nobody_goes_on_with(folder: Path, repo: str, since: float) -> None:
    """The rest of a download of huggingface_hub 2.9 that was broken off after `since`:
    gigabytes that no later download uses (see `already_here`). Whoever still writes
    such a file holds its lock, and then it stays."""
    if fcntl is None:
        return                          # Windows: nobody can tell, so it stays too
    name = f"models--{repo.replace('/', '--')}"
    for path in (folder / name / "blobs").glob("*.*.incomplete"):
        lock = folder / ".locks" / name / f"{path.name.split('.')[0]}.lock"
        if path.stat().st_mtime < since or not lock.is_file():
            continue
        with open(lock, "rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            path.unlink(missing_ok=True)


async def ask_for_a_word(base_url: str, model: str) -> None:
    """Ends when a server on this computer has answered, however long it loads."""
    async with httpx.AsyncClient(timeout=None) as client:
        await client.post(f"{base_url}/chat/completions", json={
            "model": model, "max_tokens": 1,
            "messages": [{"role": "user", "content": "Hi"}]})


@dataclass
class Download:
    """What a program brings of a model from Hugging Face before it loads it. The
    program says nothing of how far it is, but what has arrived is on the disk."""
    folder: Path
    repo: str
    names: set[str] | None          # None: all of its weights
    size: int
    began: float | None = None      # when the program was started
    here: int = 0                   # as of the last look

    def look(self) -> int:
        """How many bytes are still to come."""
        if self.here < self.size:
            self.here = min(already_here(self.folder, self.repo, self.names, self.began),
                            self.size)
            if self.size - self.here < max(self.size / 100, 1e7):
                self.here = self.size           # the sizes are rounded to 10 MB
        return self.size - self.here


def stable_id(engine: str, served_model: str) -> str:
    """The same for the same model, so that its name is, too."""
    return "lr_" + hashlib.sha256(f"{engine} {served_model}".encode()).hexdigest()[:8]


_REF_RE = re.compile(r"local:(mlx|llamacpp)-lr_[0-9a-f]{8}(?:-\d+)?/(.+)")


def model_in(ref: str) -> str | None:
    """The model in the name of one that Manifold runs on this computer."""
    match = _REF_RE.fullmatch(ref)
    return match and match[2]


def named_now(ref: str) -> str:
    """Before Phase 583 a model had another name after each start, and agent
    sessions and aliases still hold such names. This is the one it has now."""
    match = _REF_RE.fullmatch(ref)
    return f"local:{match[1]}-{stable_id(match[1], match[2])}/{match[2]}" if match else ref


def not_running(model: str) -> str:
    return (f"{model} is not running on this computer now. Start it in "
            f"Manifold, under Models.")


def started_at(pid: int) -> tuple[int, str] | None:
    """(its parent, when it began) of a process. None: there is none, or this
    computer has no `ps` (Windows). Together with the number, the second says which
    process it is: a number is given to another one later."""
    try:
        done = subprocess.run(
            ["ps", "-o", "ppid=,lstart=", "-p", str(int(pid))], capture_output=True,
            env={**for_programs(), "LC_ALL": "C", "TZ": "UTC"}, timeout=5,
            encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    parent, _, began = done.stdout.strip().partition(" ")
    return (int(parent), began.strip()) if parent.isdigit() and began else None


def _pick_free_port(used: set[int]) -> int:
    for port in range(PORT_RANGE_START, PORT_RANGE_END + 1):
        if port in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise LocalRunnerError(503, "no free loopback port available for local runner")


@dataclass
class ManagedRunner:
    id: str
    engine: str                     # "mlx" | "llamacpp"
    model: str
    served_model: str
    port: int
    argv: list[str]
    context_length: int | None
    started_at: str
    status: str = "running"         # "running" | "stopped" | "failed"
    exit_code: int | None = None
    stopped_at: str | None = None
    proc: Any = field(default=None, repr=False)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_TAIL_LINES), repr=False)
    dead: str | None = None         # the line that says it will never answer again
    no_thinking: bool = False       # told to answer without thinking first
    download: Download | None = None        # None: nobody knows what it brings
    # False: MLX has not loaded its model yet. llama-server says that itself.
    answers: bool = True
    _reader_task: asyncio.Task | None = field(default=None, repr=False)
    _first_task: asyncio.Task | None = field(default=None, repr=False)

    @property
    def endpoint_name(self) -> str:
        return f"{self.engine}-{self.id}"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def brain_ref(self) -> str:
        return f"local:{self.endpoint_name}/{self.served_model}"

    def to_dict(self) -> dict:
        pid = getattr(self.proc, "pid", None) if self.status == "running" else None
        return {
            "id": self.id,
            "engine": self.engine,
            "model": self.model,
            "served_model": self.served_model,
            "endpoint_name": self.endpoint_name,
            "host": "127.0.0.1",
            "port": self.port,
            "base_url": self.base_url,
            "brain_ref": self.brain_ref,
            "context_length": self.context_length,
            "no_thinking": self.no_thinking,
            # Both the same: all of it is here. None: a file of our own library,
            # or nobody can tell.
            "download": {"bytes_done": self.download.here,
                         "total_bytes": self.download.size} if self.download else None,
            "status": self.status,
            "pid": pid,
            "exit_code": self.exit_code,
            "reason": (why_it_failed([self.dead] if self.dead else self.logs) if self.status == "failed"
                       else None),
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "log_tail": list(self.logs)[-40:],
        }


class LocalRunnerManager:
    """Supervises managed local MLX and llama-server subprocesses on 127.0.0.1."""

    def __init__(
        self,
        *,
        library_dir_fn: Callable[[], Path],
        which: Callable[[str], str | None] = which_with_fallback,
        spawn_fn: Callable[..., Any] | None = None,
        apple_silicon: bool | None = None,
        mlx_module_probe: Callable[[], bool] | None = None,
        db: Any = None,
        look_up: Callable[[str], Any] | None = None,
        ask_first: Callable[[str, str], Any] | None = None,
    ):
        self._library_dir_fn = library_dir_fn
        self._which = which
        self._spawn = spawn_fn or self._default_spawn
        self._apple_silicon = apple_silicon
        self._mlx_module_probe = mlx_module_probe
        self._runners: dict[str, ManagedRunner] = {}
        self._db = db                   # None: nothing is known after a restart
        self._ending: asyncio.Task | None = None
        self._look_up = look_up         # a model's metadata, as hf_lookup.py gives it
        self._ask_first = ask_first or ask_for_a_word

    def recall(self) -> None:
        """At the start: list what ran when Manifold was closed, so that it can be
        started again. After a crash such a server is still there, with gigabytes of
        memory, and nobody reads what it prints. It is ended, not taken over."""
        rows = self._db.list_local_runners() if self._db is not None else []
        for row in rows:
            self._runners[row["id"]] = ManagedRunner(
                **{name: row[name] for name in ("id", "engine", "model", "served_model",
                                                "port", "context_length", "started_at")},
                argv=[], status="stopped", no_thinking=bool(row["no_thinking"]))
        left = [row for row in rows if row["pid"]]
        if left:
            self._ending = asyncio.create_task(self._end_what_is_left(left))

    async def _end_what_is_left(self, rows: list[dict]) -> None:
        def there(row: dict) -> bool:
            # Without its start time nothing shows that a process is ours.
            now = started_at(row["pid"]) if row["process_began"] else None
            return now is not None and now[1] == row["process_began"]

        for row in rows:
            for sign, seconds in ((signal.SIGTERM, STOP_GRACE_SECONDS),
                                  (getattr(signal, "SIGKILL", signal.SIGTERM), 2.0)):
                if not await asyncio.to_thread(there, row):
                    break
                logger.warning("ending the server of %s (process %d), which ran on "
                               "after Manifold", row["served_model"], row["pid"])
                with contextlib.suppress(OSError):
                    os.kill(row["pid"], sign)
                until = asyncio.get_running_loop().time() + seconds
                while (asyncio.get_running_loop().time() < until
                       and await asyncio.to_thread(there, row)):
                    await asyncio.sleep(0.1)
            self._db.local_runner_process(row["id"], None, None)

    async def _write_down(self, runner: ManagedRunner) -> None:
        """What `recall` needs. Only of a process that is our own child."""
        if self._db is None:
            return
        pid = getattr(runner.proc, "pid", None)
        said = await asyncio.to_thread(started_at, pid) if pid else None
        if runner.status != "running":
            return                      # it has ended meanwhile
        ours = said is not None and said[0] == os.getpid()
        self._db.save_local_runner(
            {name: getattr(runner, name) for name in (
                "id", "engine", "model", "served_model", "port", "context_length",
                "started_at", "no_thinking")}
            | {"pid": pid if ours else None, "process_began": said[1] if ours else None})

    def _forget(self, runner: ManagedRunner) -> None:
        if self._db is not None:
            self._db.delete_local_runner(runner.id)

    @staticmethod
    async def _default_spawn(argv: list[str]) -> Any:
        # Both can load a model from Hugging Face, also one that needs a token.
        return await asyncio.create_subprocess_exec(
            *argv, env=for_programs("HF_TOKEN"),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    async def _what_it_downloads(self, engine: str, model: str,
                                 on_gpu: bool) -> Download | None:
        """The program downloads the model by itself, and looks at neither the disk
        nor the memory first. So a name was enough to fill the disk (Phase 600).
        What cannot fit is refused here. None: nobody can tell what it brings."""
        if self._look_up is None or "/" not in model:
            return None
        try:
            meta = await asyncio.wait_for(self._look_up(model), SIZE_SECONDS)
        except asyncio.TimeoutError:
            return None
        size_gb = least_download_gb(meta, model)
        if size_gb is None or bool(meta.get("is_gguf")) != (engine == "llamacpp"):
            return None                 # the program says itself what is wrong
        repo, tag = split_model_ref(model)
        names = None
        if engine == "llamacpp":
            entry = gguf_of_tag(meta["gguf_files"], tag)
            names = {*entry["files"], *([entry["projector"]["file"]]
                                        if entry.get("projector") else [])}
        folder = downloads_folder(engine, for_programs())
        size = int(size_gb * 1e9)
        download = Download(folder, repo, names, size)

        def look() -> str | None:
            coming = download.look()
            if not coming:
                return None
            memory = localmodels.memory_gb()
            apple = is_apple_silicon() if self._apple_silicon is None else self._apple_silicon
            if apple and on_gpu and memory and size > memory * 1e9:
                return (f"it is {describe_size(size)}, and this computer has "
                        f"{describe_size(int(memory * 1e9))} of memory. Take a smaller "
                        "one, or run it on a GPU machine")
            there = next(p for p in (folder, *folder.parents) if p.is_dir())
            try:
                keep_room(there, coming)
            except OSError as exc:
                return f"{exc.strerror}. Free some space, or take a smaller one"
            return None

        try:
            why = await asyncio.to_thread(look)
        except OSError as exc:
            logger.warning("could not look for %s in %s: %s", model, folder, exc)
            return None
        if why:
            raise LocalRunnerError(409, f"{model} was not downloaded: {why}.")
        return download

    async def how_far(self, brain_ref: str) -> str:
        """What one that does not answer yet is doing: "still …"."""
        await self.look_at_downloads()
        for runner in self._runners.values():
            load = runner.download
            if runner.brain_ref == brain_ref and load and load.here < load.size:
                return (f"being downloaded to this computer, {describe_size(load.here)} "
                        f"of {describe_size(load.size)} so far")
        return "loading on this computer"

    async def look_at_downloads(self) -> None:
        """How far the models are that are on their way: for `list_runners`."""
        for runner in list(self._runners.values()):
            if runner.status == "running" and runner.download is not None:
                try:
                    await asyncio.to_thread(runner.download.look)
                except OSError as exc:
                    logger.warning("could not look how far %s is: %s", runner.model, exc)

    async def _refuse_without_a_switch(self, model: str) -> None:
        """Both programs pass over the wish without a word when the chat template of
        the model has no switch for it. Not when we cannot tell."""
        if "/" not in model:
            template = await asyncio.to_thread(
                localmodels.chat_template, self._library_dir_fn() / model)
            there = THINKING_SWITCH in template if template else None
        elif self._look_up is None:
            return
        else:
            try:
                meta = await asyncio.wait_for(self._look_up(model), SIZE_SECONDS)
            except asyncio.TimeoutError:
                return
            there = meta.get("thinking_switch")
        if there is False:
            raise LocalRunnerError(
                422, f"{model} cannot be told to answer without thinking first: its "
                "chat template has no switch for that. It was not started. Start it "
                "without that choice: it then thinks as it always does, or not at all.")

    def detect(self) -> dict[str, dict]:
        """Truthful availability check of local workstation inference engines."""
        mlx_cmd = detect_mlx_command(
            which=self._which,
            apple_silicon=self._apple_silicon,
            module_probe=self._mlx_module_probe,
        )
        llama_cmd = detect_llamacpp_command(which=self._which)
        ollama_bin = self._which("ollama")
        return {
            "mlx": {
                "available": mlx_cmd is not None,
                "apple_silicon": (
                    is_apple_silicon()
                    if self._apple_silicon is None
                    else self._apple_silicon
                ),
                "command": mlx_cmd,
                "note": (
                    "Apple Silicon MLX server ready"
                    if mlx_cmd is not None
                    else "Requires Apple Silicon macOS with `mlx-lm` installed"
                ),
            },
            "llamacpp": {
                "available": llama_cmd is not None,
                "command": llama_cmd,
                "note": (
                    "llama-server ready"
                    if llama_cmd is not None
                    else "Install llama.cpp (`brew install llama.cpp`) to enable llama-server"
                ),
            },
            "ollama": {
                "available": bool(ollama_bin),
                "command": [ollama_bin] if ollama_bin else None,
            },
        }

    def list_runners(self) -> list[dict]:
        return [r.to_dict() for r in self._runners.values()]

    def running_endpoints(self) -> list[dict]:
        """Active loopback endpoints for BrainRegistry + Gateway discovery."""
        out: list[dict] = []
        for r in self._runners.values():
            if r.status != "running":
                continue
            out.append({
                "name": r.endpoint_name,
                "base_url": r.base_url,
                "engine": r.engine,
                "model": r.served_model,
                "context_length": r.context_length,
                "embeddings": "--embeddings" in r.argv,
                "answers": r.answers,
            })
        return out

    async def start_runner(
        self,
        *,
        engine: str,
        model: str,
        port: int | None = None,
        ctx_size: int = 32768,
        max_tokens: int | None = None,
        n_gpu_layers: int = 999,
        parallel: int = 1,
        cache_type_k: str = "q8_0",
        cache_type_v: str = "q8_0",
        flash_attn: bool = True,
        no_thinking: bool = False,
    ) -> dict:
        eng = (engine or "").strip().lower()
        if eng not in SUPPORTED_ENGINES:
            raise LocalRunnerError(
                422,
                f"engine must be one of: {', '.join(SUPPORTED_ENGINES)}; got {engine!r}",
            )

        if self._ending is not None:    # it has the memory, and maybe the port
            await asyncio.wait({self._ending})
        download = await self._what_it_downloads(
            eng, (model or "").strip(), n_gpu_layers > 0)
        used_ports = {
            r.port for r in self._runners.values() if r.status == "running"
        }
        if port is not None:
            if not (1024 <= int(port) <= 65535):
                raise LocalRunnerError(422, "port must be between 1024 and 65535")
            if int(port) in used_ports:
                raise LocalRunnerError(
                    409, f"loopback port {port} is already in use by another local runner"
                )
            chosen_port = int(port)
        else:
            chosen_port = _pick_free_port(used_ports)

        if eng == "mlx":
            cmd_prefix = detect_mlx_command(
                which=self._which,
                apple_silicon=self._apple_silicon,
                module_probe=self._mlx_module_probe,
            )
            if cmd_prefix is None:
                raise LocalRunnerError(
                    409,
                    "MLX server is not available on this computer (requires Apple "
                    "Silicon macOS and `pip install mlx-lm`)",
                )
            argv = build_mlx_argv(
                cmd_prefix, model=model, port=chosen_port, max_tokens=max_tokens,
                memory_gb=localmodels.memory_gb(),
                no_thinking=no_thinking,
            )
            served_name = model.strip()
            ctx_len: int | None = None
        else:
            cmd_prefix = detect_llamacpp_command(which=self._which)
            if cmd_prefix is None:
                raise LocalRunnerError(
                    409,
                    "llama-server is not installed on PATH (install with `brew install llama.cpp`)",
                )
            argv, served_name = build_llamacpp_argv(
                cmd_prefix,
                model=model,
                library_dir=self._library_dir_fn(),
                port=chosen_port,
                ctx_size=ctx_size,
                n_gpu_layers=n_gpu_layers,
                parallel=parallel,
                cache_type_k=cache_type_k,
                cache_type_v=cache_type_v,
                flash_attn=flash_attn,
                no_thinking=no_thinking,
            )
            # llama-server divides --ctx-size across --parallel slots, so the
            # truthful per-request context window is ctx_size // parallel.
            ctx_len = max(1, int(ctx_size) // max(1, int(parallel)))
            if "--embeddings" in argv:
                ctx_len = min(ctx_len, LONGEST_EMBEDDED)
            # And it takes no more than the model was made for (Phase 399).
            ctx_len = min(ctx_len, _said_by(
                served_name, self._library_dir_fn(), "context_length") or ctx_len)

        if no_thinking:
            await self._refuse_without_a_switch(model.strip())

        # Defense-in-depth: guarantee loopback host flag is present in argv.
        if "--host" not in argv or argv[argv.index("--host") + 1] != "127.0.0.1":
            raise LocalRunnerError(500, "refusing to launch non-loopback local runner")

        if download is not None:
            download.began = time.time() - 1    # some disks keep whole seconds only
        try:
            proc = await self._spawn(argv)
        except OSError as exc:
            raise LocalRunnerError(502, f"failed to launch {eng} runner: {exc}") from exc

        rid, copies = stable_id(eng, served_name), 1
        while rid in self._runners and self._runners[rid].status == "running":
            copies += 1
            rid = f"{stable_id(eng, served_name)}-{copies}"
        runner = ManagedRunner(
            id=rid,
            engine=eng,
            model=model.strip(),
            served_model=served_name,
            port=chosen_port,
            argv=argv,
            context_length=ctx_len,
            no_thinking=no_thinking,
            download=download,
            answers=eng != "mlx",
            started_at=_utcnow(),
            proc=proc,
        )
        # An earlier try with the same model has had its say.
        for old in [r for r in self._runners.values() if r.status != "running"
                    and (r.engine, r.model) == (runner.engine, runner.model)]:
            del self._runners[old.id]
            self._forget(old)
        self._runners[rid] = runner
        runner._reader_task = asyncio.create_task(self._watch_runner(runner))
        if not runner.answers:
            runner._first_task = asyncio.create_task(self._wait_for_an_answer(runner))
        await self._write_down(runner)
        logger.info("Started local %s runner %s on 127.0.0.1:%d (%s)",
                    eng, rid, chosen_port, served_name)
        return runner.to_dict()

    async def _wait_for_an_answer(self, runner: ManagedRunner) -> None:
        """MLX's server lists its model and says it is healthy from its first second,
        also while it downloads it for an hour. Only an answer shows that it is there,
        and a question waits until then. So it gets one, for a single word."""
        while runner.status == "running":
            try:
                await self._ask_first(runner.base_url, runner.served_model)
            except httpx.HTTPError:             # not listening yet
                await asyncio.sleep(0.5)
            else:
                runner.answers = True           # a refusal too: whoever asks gets it
                return

    async def _watch_runner(self, runner: ManagedRunner) -> None:
        proc = runner.proc
        try:
            stdout = getattr(proc, "stdout", None)
            if stdout is not None:
                while True:
                    try:
                        line = await stdout.readline()
                    except ValueError:
                        continue    # longer than asyncio keeps, so it is lost
                    if not line:
                        break
                    text = (
                        line.decode("utf-8", errors="replace").rstrip("\r\n")
                        if isinstance(line, (bytes, bytearray))
                        else str(line).rstrip("\r\n")
                    )
                    runner.logs.append(text)
                    if _MLX_IS_DEAD in text and runner.dead is None:
                        runner.dead = text
                        proc.terminate()
            rc = await proc.wait()
            if (MLX_CACHE_LIMIT in runner.argv and runner.status == "running"
                    and any(f"unrecognized arguments: {MLX_CACHE_LIMIT}" in line
                            for line in runner.logs)):
                # A server from before 0.31. It knows everything else.
                at = runner.argv.index(MLX_CACHE_LIMIT)
                del runner.argv[at:at + 2]
                runner.logs.clear()
                runner.proc = await self._spawn(runner.argv)
                await self._write_down(runner)
                return await self._watch_runner(runner)
            runner.exit_code = int(rc) if rc is not None else 0
            await asyncio.to_thread(self._drop_rest, runner)
            if runner.status == "running":
                runner.status = ("stopped" if runner.exit_code == 0 and not runner.dead
                                 else "failed")
                runner.stopped_at = _utcnow()
                # Ended by a signal: the computer shuts down, or its memory was
                # full. Anything else would only fail again after a restart.
                if runner.exit_code >= 0 or runner.dead:
                    self._forget(runner)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("local runner %s watcher failed: %s", runner.id, exc)
            if runner.status == "running":
                runner.status = "failed"
                runner.stopped_at = _utcnow()

    async def stop_runner(self, runner_id: str) -> dict:
        runner = self._runners.get(runner_id)
        if runner is None:
            raise LocalRunnerError(404, f"local runner {runner_id} not found")
        self._forget(runner)            # before it ends: a new one has the same id
        await self._terminate_proc(runner)
        return runner.to_dict()

    def remove(self, runner_id: str) -> None:
        """Take one that does not run from the list."""
        runner = self._runners.get(runner_id)
        if runner is None:
            raise LocalRunnerError(404, f"local runner {runner_id} not found")
        if runner.status == "running":
            raise LocalRunnerError(409, f"{runner.served_model} is running. Stop it first.")
        self._forget(runner)
        del self._runners[runner_id]

    @staticmethod
    def _drop_rest(runner: ManagedRunner) -> None:
        if runner.download is not None and runner.download.began is not None:
            try:
                drop_what_nobody_goes_on_with(
                    runner.download.folder, runner.download.repo, runner.download.began)
            except OSError as exc:
                logger.warning("could not tidy up after %s: %s", runner.model, exc)

    async def _terminate_proc(self, runner: ManagedRunner) -> None:
        # First, so that nobody asks it any more and `_watch_runner` does not call
        # this a failure.
        runner.status = "stopped"
        proc = runner.proc
        if proc is not None and getattr(proc, "returncode", None) is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=STOP_GRACE_SECONDS)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
        for task in (runner._reader_task, runner._first_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        await asyncio.to_thread(self._drop_rest, runner)
        runner.exit_code = getattr(proc, "returncode", runner.exit_code)
        runner.stopped_at = runner.stopped_at or _utcnow()

    async def stop_all(self) -> None:
        if self._ending is not None:
            self._ending.cancel()       # the next start goes on with it
        for runner in list(self._runners.values()):
            if runner.status == "running":
                await self._terminate_proc(runner)
                if self._db is not None:
                    self._db.local_runner_process(runner.id, None, None)

    def kill_all(self) -> None:
        """End every runner now, without waiting. For a stop that hangs
        (backend/desktop.py), from a thread outside the event loop."""
        for runner in list(self._runners.values()):
            # Also one that `_terminate_proc` still waits for.
            if getattr(runner.proc, "returncode", 0) is None:
                try:
                    runner.proc.kill()
                except Exception:   # noqa: BLE001 - it ended by itself
                    pass
