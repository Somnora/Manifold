"""The brains registry: every model Manifold can put in the driver's seat.

Three kinds, one interface (OpenAI-compatible chat completions):

- instance:  a model served on a Manifold-launched GPU (vllm-serve /
             sglang-serve), reached over the managed SSH connection —
             the original Autopilot brain.
- local:     a model server on THIS machine (Ollama, LM Studio). The
             backend already runs on the user's machine, so these are
             plain loopback HTTP — auto-detected by probing /v1/models.
- api:       a frontier API (Anthropic, OpenAI, Gemini) via its
             OpenAI-compatible endpoint. Appears only once its key env
             var is set; keys live in .env (Settings page), never here.
- cli:       a frontier CLI the user is ALREADY logged into (claude /
             codex / gemini). Each authenticates through the provider's
             own official OAuth; Manifold shells out to the CLI and never
             sees a token - the ToS-clean way to use a subscription.

Brain refs are strings so they fit the existing agent_runs schema:
    instance:<id>   local:<endpoint>/<model>   api:<name>   cli:<name>
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from typing import AsyncIterator, Iterable

import httpx

from . import model_servers
from .breadcrumb import BREADCRUMB_DIR
from .config import Settings, for_programs, known_bin_dirs
from .frontier import fit_request
from .gateway_middleware import estimate_tokens
from .model_client import (ModelClientError, answer_events, never_reached,
                           refuse_half)

logger = logging.getLogger("manifold.brains")

CLI_END_SECONDS = 5.0        # for a CLI that is asked to stop
PROBE_TIMEOUT = 1.5          # local servers answer instantly or not at all
# One elsewhere needs longer, and one that is off would hold up every list of models.
OWN_SERVER_SECONDS = 3.0
OWN_SERVER_PAUSE_SECONDS = 30.0
DETECT_CACHE_SECONDS = 10.0


def which_with_fallback(name: str) -> str | None:
    """shutil.which, then the well-known bin dirs a GUI app's PATH misses."""
    path = shutil.which(name)
    if path:
        return path
    for folder in known_bin_dirs():
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def is_batch_file(executable: str) -> bool:
    """Windows runs a .cmd or .bat file with its command shell. The prompt was an
    argument once, and that shell looks for commands in the arguments. It goes
    another way now (Phase 351), which nobody has tried on a real Windows yet."""
    return executable.lower().endswith((".cmd", ".bat"))


@dataclass
class BrainInfo:
    # "instance:i-...", "local:ollama/llama3" (also a server of one's own), "api:claude"
    ref: str
    kind: str                # instance | local | server | api | cli
    label: str               # human name for the picker
    model: str               # model id sent in requests
    detail: str = ""         # where it lives / status note
    ready: bool = True
    # Enriched truthful metadata (Phase 121): every unknown field stays None.
    context_length: int | None = None
    raise_context: str | None = None     # how, when the engine sets it and not the model
    supports_tools: bool | None = None
    supports_reasoning: bool | None = None
    supports_vision: bool | None = None
    quantization: str | None = None
    engine: str | None = None
    location: str | None = None          # cloud_gpu | local_machine | own_server | frontier_api
    hourly_cost_usd: float | None = None
    observed_tok_per_sec: float | None = None
    # True: known to give embeddings only, so there is no talking to it.
    gives_embeddings: bool | None = None


@dataclass(frozen=True)
class _Engine:
    """Where models answer without a GPU machine of ours. `elsewhere`: not on this
    computer, or added as a server of one's own (Phase 567)."""
    name: str
    base_url: str
    key: str = ""
    elsewhere: bool = False


@dataclass(frozen=True)
class LoadedWindow:
    """How many tokens an engine lets a loaded model read, and what to do
    when that is too few."""
    tokens: int
    raise_it: str


# Ollama leaves the oldest messages out of what is too long for it and says
# nothing, so we say it. Our count is an estimate, and plain English takes
# about a quarter fewer tokens than it says: only what is clearly too long is
# refused. Nothing gives a model a window so small that a request below
# NEVER_TOO_LONG tokens would be, so the engine is not asked about those.
CLEARLY_TOO_LONG = 1.5
NEVER_TOO_LONG = 2048
# vLLM and llama-server know neither question. On a server elsewhere two of them
# before each step of an agent cost time, and its log fills with them (Phase 569).
NEITHER_SECONDS = 600.0
RAISE_OLLAMAS_WINDOW = (
    "Ollama sets the maximum, not the model: choose a larger context length in "
    "Ollama's settings, or start it with OLLAMA_CONTEXT_LENGTH=32768")
RAISE_LMSTUDIOS_WINDOW = (
    "LM Studio sets the maximum, not the model: load the model there again with a "
    "larger context length")


RAISE_OUR_OWN = (
    "Manifold started it with that maximum: stop it under Models, and start it again "
    "with a larger number of tokens")


class ExternalBrainClient:
    """OpenAI-compatible chat against a plain HTTP endpoint (local or API).

    Presents the same chat_stream/chat_completion surface as ModelClient,
    so the agent loop and chat-tools executor are brain-agnostic. `port` is
    accepted and ignored (instance clients need it; HTTP brains do not).

    Holds one lazily created pooled httpx.AsyncClient with streaming-safe
    timeouts instead of opening a fresh TCP/TLS pool on every turn.
    """

    def __init__(self, base_url: str, *, api_key: str = "",
                 timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout
        # An Ollama behind a key cuts as well. What else has a key is a paid API.
        self.may_cut = not api_key
        self._client: httpx.AsyncClient | None = None
        # "ollama" or "lmstudio", once it answered a question that only it knows.
        self._engine: str | None = None
        self._signs_as: str | None = None       # who owns its models, it says
        # The window of a llama-server that Manifold started.
        self.started_with: int | None = None
        # Until when a server that answered "no such page" to both is left alone.
        self._neither_until = 0.0

    @property
    def engine(self) -> str | None:
        """What runs there, as far as it said so itself."""
        return self._engine or self._signs_as

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=self._timeout,
                    write=30.0,
                    pool=10.0,
                ),
                limits=httpx.Limits(
                    max_connections=32,
                    max_keepalive_connections=16,
                ),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            client = self._client
            self._client = None
            await client.aclose()

    def _refused(self, status: int, body: str) -> ModelClientError:
        return ModelClientError(
            f"the model at {self.base_url} answered {status}: {body[:200]}",
            status=status, body=body)

    def _unreachable(self, exc: Exception) -> ModelClientError:
        return ModelClientError(
            f"the model at {self.base_url} could not be reached: "
            f"{type(exc).__name__}: {exc}".rstrip(": "),
            unreachable=never_reached(exc))

    async def _post_json(self, path: str, payload: dict) -> dict:
        client = self._get_client()
        try:
            resp = await client.post(
                f"{self.base_url}{path}",
                json=payload, headers=self._headers,
            )
        except httpx.HTTPError as exc:
            raise self._unreachable(exc)
        if resp.status_code != 200:
            raise self._refused(resp.status_code, resp.text)
        try:
            body = resp.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ModelClientError(
                f"the model at {self.base_url} did not answer with a JSON "
                f"object", status=resp.status_code, body=resp.text)
        return body

    async def _refuse_what_would_be_cut(self, payload: dict) -> None:
        """Raises for a request that Ollama would answer without its oldest
        messages, and LM Studio not at all. In the words that Claude Code knows
        ("prompt is too long"), with what to change."""
        if not self.may_cut:
            return
        tokens = estimate_tokens(payload)
        if tokens <= NEVER_TOO_LONG:
            return
        window = await self.loaded_window(str(payload.get("model") or ""))
        if window is not None and tokens > CLEARLY_TOO_LONG * window.tokens:
            raise ModelClientError(
                f"prompt is too long: {tokens} tokens > {window.tokens} maximum (the first "
                f"number is an estimate). {window.raise_it}.", status=400)

    async def chat_completion(self, port: int, payload: dict) -> dict:
        await self._refuse_what_would_be_cut(payload)
        body = await self._post_json(
            "/chat/completions", fit_request(self.base_url, payload))
        refuse_half(body)
        return body

    async def count_short_prompt(self, port: int, payload: dict) -> int | None:
        """The tokens of a short prompt. MLX, Ollama and LM Studio have no way
        to ask for them, but say them with every answer, so this has the model
        write one token. Not `tokenize`: whoever counts a long conversation
        must not have it read for that."""
        body = await self.chat_completion(port, {**payload, "max_tokens": 1})
        count = (body.get("usage") or {}).get("prompt_tokens")
        return count if isinstance(count, int) else None

    async def embeddings(self, port: int, payload: dict) -> dict:
        """POST <base>/embeddings (Ollama and LM Studio both serve it)."""
        return await self._post_json("/embeddings", payload)

    async def model_info(self, port: int) -> dict:
        """GET <base>/models: what this server answers to."""
        client = self._get_client()
        try:
            resp = await client.get(
                f"{self.base_url}/models",
                headers=self._headers,
                timeout=10.0,
            )
        except httpx.HTTPError as exc:
            raise self._unreachable(exc)
        if resp.status_code != 200:
            raise self._refused(resp.status_code, resp.text)
        try:
            body = resp.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ModelClientError(
                f"the model at {self.base_url} did not answer /models with a "
                f"JSON object", status=resp.status_code, body=resp.text)
        rows = body.get("data")
        owner = (rows[0].get("owned_by") if isinstance(rows, list) and rows
                 and isinstance(rows[0], dict) else None)
        self._signs_as = owner if owner in ("vllm", "sglang", "llamacpp") else None
        return body

    async def loaded_window(self, model: str) -> LoadedWindow | None:
        """How many tokens this engine lets `model` read, None when it does
        not say (llama-server, mlx_lm.server) or has not loaded it. Of a
        llama-server that Manifold started we know it.

        Ollama and LM Studio give a model 4,096 on most computers, whatever
        it can. Ollama leaves the oldest messages out of a longer request and
        answers without a word about it. It knows the number only of a model
        that is loaded, so this loads it; the request that comes next would do
        the same."""
        if self.started_with:
            return LoadedWindow(self.started_with, RAISE_OUR_OWN)
        windows = await self.loaded_windows()
        name = self.name_in_windows(model)
        if name not in windows and self._engine == "ollama":
            with contextlib.suppress(httpx.HTTPError):
                await self._get_client().post(
                    f"{self.base_url.removesuffix('/v1')}/api/generate", json={"model": name},
                    headers=self._headers)
            windows = await self.loaded_windows()
        return windows.get(name)

    def name_in_windows(self, model: str) -> str:
        """Ollama lists a model without a tag by its full name."""
        if self._engine == "ollama" and ":" not in model.rsplit("/", 1)[-1]:
            return model + ":latest"
        return model

    async def loaded_windows(self) -> dict[str, LoadedWindow | None]:
        """loaded_window of every model that is loaded. Loads nothing."""
        if (not self.base_url.endswith("/v1")
                or asyncio.get_running_loop().time() < self._neither_until):
            return {}
        root = self.base_url.removesuffix("/v1")
        found: dict[str, LoadedWindow | None] = {}

        def add(name, tokens, raise_it: str) -> None:
            tokens = _positive_int(tokens)
            found[name] = tokens and LoadedWindow(tokens, raise_it)

        try:
            if self._engine != "lmstudio":
                rows = await self._models_at(f"{root}/api/ps")
                if rows is not None:
                    self._engine = "ollama"
                    for row in rows:
                        add(row.get("name"), row.get("context_length"), RAISE_OLLAMAS_WINDOW)
                    return found
            if self._engine != "ollama":
                rows = await self._models_at(f"{root}/api/v1/models")
                if rows is not None:
                    self._engine = "lmstudio"
                    for row in rows:
                        for one in row.get("loaded_instances") or []:
                            config = one.get("config") if isinstance(one, dict) else None
                            if isinstance(config, dict):
                                for name in (row.get("key"), one.get("id")):
                                    add(name, config.get("context_length"),
                                        RAISE_LMSTUDIOS_WINDOW)
            if self._engine is None:
                self._neither_until = asyncio.get_running_loop().time() + NEITHER_SECONDS
        except (httpx.HTTPError, ValueError):
            pass
        return found

    async def _models_at(self, url: str) -> list[dict] | None:
        """None from a server that has no such list. ValueError when it did not say."""
        resp = await self._get_client().get(url, timeout=5.0, headers=self._headers)
        if resp.status_code not in (200, 404, 405):
            raise ValueError(f"it answered {resp.status_code}")
        body = resp.json() if resp.status_code == 200 else None
        if not isinstance(body, dict) or "models" not in body:
            return None
        return [row for row in body["models"] or [] if isinstance(row, dict)]

    async def chat_stream(self, port: int,
                          payload: dict) -> AsyncIterator[str]:
        """Whole SSE events, each ending in a blank line: the same contract
        as ModelClient.chat_stream."""
        await self._refuse_what_would_be_cut(payload)
        payload = {**fit_request(self.base_url, payload), "stream": True}
        client = self._get_client()
        try:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                json=payload, headers=self._headers,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")
                    raise self._refused(resp.status_code, body)
                async for event in answer_events(resp):
                    yield event
        except httpx.HTTPError as exc:
            raise self._unreachable(exc)


# Frontier CLIs usable as brains. Each entry: how to invoke non-interactive
# mode (verified against the installed CLIs' --help on 2026-07-13) and which
# provider login it rides on. No tokens pass through Manifold - the CLI's
# own official OAuth session does the auth.
CLI_ADAPTERS = {
    "claude": {"provider": "Claude (Anthropic)"},
    "codex": {"provider": "ChatGPT (OpenAI)"},
    "gemini": {"provider": "Google"},
}


_PART_NAMES = {"image_url": "a picture", "input_audio": "a sound recording", "file": "a file"}
_LEFT_OUT = "[{} was sent here. You cannot see it: only text reaches you this way. Say so if it matters.]"


def _flatten_messages(messages: list[dict]) -> str:
    """One prompt string from a chat history - frontier CLIs take a single
    prompt, not a message array. Roles are labeled so the model keeps the
    system/user/assistant structure. What is no text (a picture) cannot go with
    it, and the model is told so where it stood (Phase 462): without a word it
    answered as if nobody had sent one."""
    parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):   # OpenAI content-parts
            content = " ".join(
                str(p.get("text") or "") if p.get("type") == "text"
                else _LEFT_OUT.format(_PART_NAMES.get(p.get("type"), "an attachment"))
                for p in content if isinstance(p, dict))
        parts.append(f"[{m.get('role', 'user')}]\n{content}")
    return "\n\n".join(parts)


# An empty folder for claude, codex and gemini. Not below the data folder: Gemini
# takes the first .env above it, and there that would be ours, with every key
# (Phase 357).
WORK_FOLDER = BREADCRUMB_DIR / "scratch"
_COLORS = re.compile(r"\x1b\[[0-9;]*m")
_LOGIN = re.compile(r"log(ged)?[ -]?in\b|\bauth|credential|api[ _]key|\b401\b", re.I)


def _claude_said(stdout: str) -> dict | None:
    """The JSON that `claude -p --output-format json` prints, also when it fails."""
    try:
        said = json.loads(stdout)
    except ValueError:
        return None
    return said if isinstance(said, dict) else None


class CliBrainClient:
    """A frontier CLI (claude / codex / gemini) as a chat brain.

    Runs the CLI as a subprocess per turn - argv list, no shell, cwd set to
    an empty scratch dir so an agentic CLI has nothing to poke at. The
    prompt goes through stdin: an argument may be 128 KB long on Linux and
    all of them 32 KB on Windows, and `ps` shows them to everybody. Same
    chat surface as ModelClient, so the agent loop cannot tell the
    difference. Turn-at-once (no token streaming), like the tools chat.
    """

    def __init__(self, name: str, executable: str, *, timeout: float = 280.0):
        self.name = name
        self.executable = executable
        self._timeout = timeout
        self._workdir = WORK_FOLDER

    async def _run(self, argv: list[str], prompt: str) -> str:
        self._workdir.mkdir(parents=True, exist_ok=True)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=str(self._workdir), env=self._env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            raise ModelClientError(f"{self.name} CLI vanished from PATH")
        except OSError as exc:
            raise ModelClientError(f"{self.name} CLI did not start: {exc}")
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode(errors="replace")),
                timeout=self._timeout)
        except asyncio.TimeoutError:
            await self._end(proc)
            raise ModelClientError(
                f"{self.name} CLI took over {self._timeout:.0f}s - aborted")
        except asyncio.CancelledError:      # the run was cancelled meanwhile
            await self._end(proc)
            raise
        said = stdout.decode(errors="replace")
        if proc.returncode != 0:
            raise self._failed(proc.returncode, said, stderr.decode(errors="replace"))
        return said

    def _env(self) -> dict[str, str]:
        env = for_programs()
        if self.name == "gemini":
            # Without it Gemini refuses every folder that nobody has called trusted
            # in its window. This one is Manifold's own and empty (Phase 357).
            env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
        return env

    def _failed(self, code: int, stdout: str, stderr: str) -> ModelClientError:
        """With the program's own reason. Claude Code has it in its JSON; Codex and
        Gemini end with it, after their warnings and every try (Phase 357)."""
        said = _claude_said(stdout) if self.name == "claude" else None
        why = str((said or {}).get("result") or (said or {}).get("subtype") or "").strip()
        if not why:
            lines = _COLORS.sub("", stderr if stderr.strip() else stdout).split("\n")
            why = next((line.strip() for line in reversed(lines) if line.strip()), "")
        hint = f" (is it logged in? run `{self.name}` once in a terminal)"
        return ModelClientError(
            f"{self.name} CLI exited {code}: {why[:400] or 'it gave no reason'}"
            + (hint if not why or _LOGIN.search(why) else ""))

    @staticmethod
    async def _end(proc) -> None:
        """Asks it to stop before it is killed: what npm installs is a small
        program that passes this on to the real one, and killed it would leave
        the real one at work. Waits for it either way; without that it stays a
        zombie for the life of the backend (Phase 114)."""
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), CLI_END_SECONDS)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()

    async def _answer(self, prompt: str) -> str:
        if self.name == "claude":
            # Print mode; JSON output carries the reply in .result.
            out = await self._run([self.executable, "-p",
                                   "--output-format", "json"], prompt)
            said = _claude_said(out)
            if said is None:
                return out.strip()
            if said.get("is_error"):
                raise self._failed(0, out, "")
            return str(said.get("result") or "")
        if self.name == "codex":
            # Non-interactive exec; the final message lands in a temp file
            # (--output-last-message), read-only sandbox, no session litter.
            with tempfile.NamedTemporaryFile(suffix=".txt",
                                             delete=False) as tmp:
                last = tmp.name
            try:
                await self._run([self.executable, "exec", "-",   # from stdin
                                 "--skip-git-repo-check", "-s", "read-only",
                                 "--output-last-message", last], prompt)
                from pathlib import Path as _P
                return _P(last).read_text(encoding="utf-8", errors="replace").strip()
            finally:
                try:
                    os.unlink(last)
                except OSError:
                    pass
        if self.name == "gemini":
            # Without a terminal as its stdin it reads the prompt from there.
            out = await self._run([self.executable, "-o", "text"], prompt)
            return out.strip()
        raise ModelClientError(f"no adapter for CLI brain '{self.name}'")

    async def chat_completion(self, port: int, payload: dict) -> dict:
        text = await self._answer(_flatten_messages(payload.get("messages", [])))
        return {"choices": [{"message": {"role": "assistant",
                                         "content": text}}]}

    async def chat_stream(self, port: int,
                          payload: dict) -> AsyncIterator[str]:
        text = await self._answer(_flatten_messages(payload.get("messages", [])))
        chunk = {"choices": [{"delta": {"content": text}}]}
        yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"


def _engine_from_template(template: str | None) -> str | None:
    if not template:
        return None
    low = template.lower()
    if "vllm" in low:
        return "vllm"
    if "sglang" in low:
        return "sglang"
    if "llama" in low:
        return "llamacpp"
    return None


def _positive_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


class BrainRegistry:
    """Discovers brains and resolves a ref to a chat client."""

    def __init__(self, settings: Settings, orchestrator, queue, templates,
                 *, http_get=None, which=None, local_runners=None,
                 gives_embeddings=lambda task_id: False):
        self.settings = settings
        self.orchestrator = orchestrator
        self.queue = queue
        self.templates = templates
        self.local_runners = local_runners
        self._gives_embeddings = gives_embeddings      # Dispatcher.gives_embeddings
        # Injectable prober for tests: async (url) -> list[model_id] | None.
        self._http_get = http_get or self._probe_models
        # Injectable executable lookup for tests.
        self._which = which or which_with_fallback
        self._local_cache: tuple[float, list] | None = None
        # What each engine of the last look said: its models, or None.
        self._said: dict[str, list[str] | None] = {}
        self._silent_until: dict[str, float] = {}       # by address
        # Pooled ExternalBrainClient instances keyed by (base_url, api_key).
        self._clients: dict[tuple[str, str], ExternalBrainClient] = {}

    def _external_client(self, base_url: str, *,
                         api_key: str = "") -> ExternalBrainClient:
        key = (base_url.rstrip("/"), api_key)
        client = self._clients.get(key)
        if client is None:
            client = ExternalBrainClient(base_url, api_key=api_key)
            self._clients[key] = client
        return client

    async def aclose(self) -> None:
        """Close all pooled HTTP brain clients on backend shutdown."""
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            try:
                await client.aclose()
            except Exception:
                logger.debug("closing external brain client failed",
                             exc_info=True)

    # -- discovery ------------------------------------------------------------------

    def _observed_speeds(self) -> dict[str, float]:
        """Measured avg tokens/sec per resolved model from proxy_requests.
        Models with zero measured rows are absent (never fabricated)."""
        db = getattr(self.orchestrator, "db", None)
        if db is None or not hasattr(db, "proxy_request_summary"):
            return {}
        try:
            rows = db.proxy_request_summary()
        except Exception:
            return {}
        if not isinstance(rows, list):
            return {}
        weighted: dict[str, tuple[float, int]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            model = row.get("resolved_model")
            avg = row.get("avg_tokens_per_sec")
            count = row.get("speed_measured") or 0
            if not model or avg is None or count <= 0:
                continue
            prev_sum, prev_n = weighted.get(model, (0.0, 0))
            weighted[model] = (prev_sum + float(avg) * int(count), prev_n + int(count))
        return {
            m: round(total / n, 2)
            for m, (total, n) in weighted.items()
            if n > 0
        }

    @staticmethod
    async def _probe_models(url: str) -> list[str] | None:
        """GET <base>/models; None = server not there, [] = there, no models.

        Defensive about the BODY, not just the status code, because this
        parses a third party's JSON and a crash here 500s /brains - which
        is the brain picker, the chat, Autopilot and the distill panel all
        at once.

        A freshly installed Ollama with no models pulled answers
        `{"object": "list", "data": null}`. `.get("data", [])` does NOT
        default there: the key exists and holds null, so the old code
        iterated None and took the whole route down. Found at the
        2026-08-14 real gate, on an Ollama installed minutes earlier by
        following this project's own docs.
        """
        try:
            async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
                resp = await client.get(url)
            if resp.status_code != 200:
                return None
            body = resp.json()
            if not isinstance(body, dict):
                return []
            data = body.get("data") or []
            if not isinstance(data, list):
                return []
            return [m["id"] for m in data
                    if isinstance(m, dict) and m.get("id")]
        except (httpx.HTTPError, ValueError):
            return None

    async def _instance_brains(
        self, *, speeds: dict[str, float] | None = None
    ) -> list[BrainInfo]:
        """One brain per model endpoint on a connected instance - template
        servers AND registered endpoints (Phase 114). The first endpoint on
        a box keeps the plain `instance:<id>` ref every existing caller
        uses; any further ones are `instance:<id>:<port>`."""
        from . import serving
        db = getattr(self.orchestrator, "db", None)
        speeds = speeds if speeds is not None else self._observed_speeds()
        out = []
        firsts: set[str] = set()
        for ep in serving.list_serving_endpoints(
                self.templates, db,
                connections=self.orchestrator.connections):
            first = ep.instance_id not in firsts
            firsts.add(ep.instance_id)
            hourly_cost_usd: float | None = None
            context_length: int | None = None
            quantization: str | None = None
            machine = ep.instance_id if db is None else db.machine_name(ep.instance_id)
            if db is not None:
                try:
                    launch = db.find_launch_by_instance(ep.instance_id)
                    if isinstance(launch, dict):
                        cents = launch.get("hourly_rate_cents")
                        if isinstance(cents, (int, float)) and not isinstance(cents, bool):
                            hourly_cost_usd = round(float(cents) / 100.0, 4)
                except Exception:
                    pass
                if not ep.registered and ep.task_id:
                    try:
                        task = db.get_task(ep.task_id)
                        params = (task or {}).get("parameters") if isinstance(task, dict) else None
                        if isinstance(params, dict):
                            for key in ("max_model_len", "ctx_size", "max_context", "context_length"):
                                parsed = _positive_int(params.get(key))
                                if parsed is not None:
                                    # llama.cpp shares it among its slots.
                                    if key == "ctx_size":
                                        slots = _positive_int(params.get("parallel")) or 1
                                        parsed = parsed // slots or None
                                    context_length = parsed
                                    break
                            q = params.get("quantization")
                            if isinstance(q, str) and q.strip():
                                quantization = q.strip()
                    except Exception:
                        pass
            embeds = self._gives_embeddings(ep.task_id)
            out.append(BrainInfo(
                ref=(f"instance:{ep.instance_id}" if first
                     else f"instance:{ep.instance_id}:{ep.port}"),
                kind="instance",
                label=f"{ep.model_id} (GPU machine"
                      + (", registered" if ep.registered else "")
                      + (", embeddings only" if embeds else "") + ")",
                model=ep.model_id,
                detail=f"on {machine}, port {ep.port}",
                context_length=context_length,
                quantization=quantization,
                engine=_engine_from_template(ep.template),
                location="cloud_gpu",
                hourly_cost_usd=hourly_cost_usd,
                observed_tok_per_sec=speeds.get(ep.model_id),
                gives_embeddings=embeds or None,
            ))
        return out

    def _engines(self) -> list[_Engine]:
        """The engines of config.yaml, then the servers added under Settings."""
        found = [_Engine(ep.name, ep.base_url,
                         elsewhere=not model_servers.is_here(ep.base_url))
                 for ep in self.settings.hub.local_endpoints]
        db = getattr(self.orchestrator, "db", None)
        return found + [
            _Engine(row["name"], row["base_url"],
                    os.environ.get(model_servers.key_name(row["name"]), ""), elsewhere=True)
            for row in (db.list_model_servers() if db is not None else [])]

    async def _models_of(self, engine: _Engine,
                         speeds: dict[str, float]) -> list[tuple[str, BrainInfo]]:
        """Every model that one engine lists, none while it does not answer."""
        client = self._client_of(engine)
        reads: dict[str, int | None] | None
        if engine.elsewhere:
            reads = await self._models_elsewhere(engine)
        else:
            names = await self._http_get(f"{engine.base_url}/models")
            reads = None if names is None else dict.fromkeys(names)
        models = self._said[engine.name] = None if reads is None else list(reads)
        if not models:
            return []
        # vLLM says it with its models. Ollama and LM Studio have to be asked.
        windows = {} if any(reads.values()) else await client.loaded_windows()
        found = []
        for model in models:
            ref = f"local:{engine.name}/{model}"
            window = windows.get(client.name_in_windows(model))
            found.append((engine.name, BrainInfo(
                ref=ref, kind="server" if engine.elsewhere else "local",
                label=f"{model} ({engine.name}, "
                      + ("your own server)" if engine.elsewhere else "this computer)"),
                model=model, detail=engine.base_url,
                context_length=window.tokens if window else reads[model],
                raise_context=window and window.raise_it,
                # Of a server of one's own only its name is ours, not its program.
                engine=client.engine if engine.elsewhere else engine.name.lower(),
                location="own_server" if engine.elsewhere else "local_machine",
                observed_tok_per_sec=speeds.get(ref) or speeds.get(model),
            )))
        return found

    async def _models_elsewhere(self, engine: _Engine) -> dict[str, int | None] | None:
        """What a server on another computer lists. One that gave no answer is left
        alone for a moment, because a computer that is off takes seconds to say so."""
        now = asyncio.get_running_loop().time()
        if now < self._silent_until.get(engine.base_url, 0.0):
            return None
        try:
            async with asyncio.timeout(OWN_SERVER_SECONDS):
                found = model_servers.listed(await self._client_of(engine).model_info(0))
        except (ModelClientError, TimeoutError):
            found = None
        if found is None:
            self._silent_until[engine.base_url] = now + OWN_SERVER_PAUSE_SECONDS
        return found

    def _client_of(self, engine: _Engine) -> ExternalBrainClient:
        client = self._external_client(engine.base_url, api_key=engine.key)
        client.may_cut = True
        return client

    def look_again(self) -> None:
        """A server was added or removed: the last look no longer counts."""
        self._local_cache = None
        self._silent_until.clear()

    async def models_on(self, server: str) -> list[str] | None:
        """The models of one engine as of the last look, None while it is silent."""
        await self._all_local_brains()
        return self._said.get(server)

    def own_servers(self) -> set[str]:
        """The names of the servers that somebody added under Settings."""
        db = getattr(self.orchestrator, "db", None)
        return set() if db is None else {row["name"] for row in db.list_model_servers()}

    async def _all_local_brains(
        self, *, speeds: dict[str, float] | None = None
    ) -> list[tuple[str, BrainInfo]]:
        """(endpoint name, brain) for EVERY model a local engine lists
        (configured engines like Ollama / LM Studio + managed MLX / llama-server)."""
        speeds = speeds if speeds is not None else self._observed_speeds()
        now = asyncio.get_event_loop().time()
        if self._local_cache and now - self._local_cache[0] < DETECT_CACHE_SECONDS:
            configured = list(self._local_cache[1])
        else:
            answers = await asyncio.gather(
                *(self._models_of(engine, speeds) for engine in self._engines()))
            configured = [each for answer in answers for each in answer]
            self._local_cache = (now, configured)

        out: list[tuple[str, BrainInfo]] = list(configured)
        if self.local_runners is not None:
            for ep in self.local_runners.running_endpoints():
                ep_name = ep["name"]
                base_url = ep["base_url"]
                engine = ep["engine"]
                ctx_len = ep.get("context_length")
                embeds = ep.get("embeddings") or None
                only = ", embeddings only" if embeds else ""
                # MLX lists every MLX model on this disk, and from its first second
                # the one that it is still downloading (`_wait_for_an_answer`).
                models = ([ep["model"]] if ep["answers"] else None) if engine == "mlx" \
                    else await self._http_get(f"{base_url}/models")
                if models:
                    for model in models:
                        ref = f"local:{ep_name}/{model}"
                        out.append((ep_name, BrainInfo(
                            ref=ref, kind="local",
                            label=f"{model} ({engine}, managed local{only})",
                            model=model, detail=base_url,
                            ready=True,
                            context_length=ctx_len,
                            engine=engine,
                            location="local_machine",
                            observed_tok_per_sec=speeds.get(ref) or speeds.get(model),
                            gives_embeddings=embeds,
                        )))
                else:
                    # Runner process is alive but /v1/models has not answered
                    # yet (still downloading or loading weights). Show it
                    # truthfully with ready=False instead of hiding it.
                    model = ep["model"]
                    ref = f"local:{ep_name}/{model}"
                    out.append((ep_name, BrainInfo(
                        ref=ref, kind="local",
                        label=f"{model} ({engine}, managed local{only})",
                        model=model, detail=f"{base_url} (loading)",
                        ready=False,
                        context_length=ctx_len,
                        engine=engine,
                        location="local_machine",
                        observed_tok_per_sec=speeds.get(ref) or speeds.get(model),
                        gives_embeddings=embeds,
                    )))
        return out

    async def _local_brains(
        self, *, speeds: dict[str, float] | None = None
    ) -> list[BrainInfo]:
        """All models on every local engine (Phase 121 removed the 8-model cap)."""
        return [brain for _, brain in await self._all_local_brains(speeds=speeds)]

    def _cli_brains(self) -> list[BrainInfo]:
        out = []
        for name in self.settings.hub.cli_brains:
            adapter = CLI_ADAPTERS.get(name)
            if adapter is None:
                continue
            path = self._which(name)
            if not path or is_batch_file(path):
                continue      # not installed, or not tried -> not offered
            out.append(BrainInfo(
                ref=f"cli:{name}", kind="cli",
                label=f"{name} CLI (your {adapter['provider']} login)",
                model=name, detail=path,
                engine="cli",
                location="frontier_api",
            ))
        return out

    def _api_brains(
        self, *, speeds: dict[str, float] | None = None
    ) -> list[BrainInfo]:
        speeds = speeds if speeds is not None else self._observed_speeds()
        out = []
        for brain in self.settings.hub.api_brains:
            if not os.environ.get(brain.api_key_env, ""):
                continue     # no key -> not offered; never a broken option
            out.append(BrainInfo(
                ref=f"api:{brain.name}", kind="api",
                label=f"{brain.model} ({brain.name} API)",
                model=brain.model,
                detail=f"key from {brain.api_key_env}",
                supports_tools=True,
                engine="api",
                location="frontier_api",
                observed_tok_per_sec=speeds.get(brain.model),
            ))
        return out

    async def local_brains(self) -> list[BrainInfo]:
        """Every READY model the local engines are serving right now (Ollama,
        LM Studio, managed MLX, managed llama-server). Feeds /v1 gateway routing."""
        return [
            brain for _, brain in await self._all_local_brains()
            if brain.ready
        ]

    async def loading_brains(self) -> list[BrainInfo]:
        """The models that Manifold has started here and that do not answer yet."""
        return [brain for _, brain in await self._all_local_brains() if not brain.ready]

    async def still_coming(self, refs: Iterable[str]) -> str | None:
        """What to say of the model among these that Manifold has started on this
        computer, and that does not answer yet. None: there is none."""
        from .local_runners import model_in, named_now
        asked = {name for ref in refs if model_in(ref) for name in (ref, named_now(ref))}
        for brain in await self.loading_brains() if asked else ():
            if brain.ref in asked:
                return (f"{brain.model} is still "
                        f"{await self.local_runners.how_far(brain.ref)}. "
                        "It answers when it is loaded.")
        return None

    def api_brains(self) -> list[BrainInfo]:
        """The frontier APIs whose key is configured."""
        return self._api_brains()

    async def list_brains(self) -> list[BrainInfo]:
        speeds = self._observed_speeds()
        return (await self._instance_brains(speeds=speeds)
                + await self._local_brains(speeds=speeds)
                + self._cli_brains()
                + self._api_brains(speeds=speeds))

    # -- resolution -----------------------------------------------------------------

    def resolve(self, ref: str) -> tuple[object, str, int]:
        """ref -> (chat client, model id, port). Raises ValueError with a
        human-readable reason when the ref cannot be served right now."""
        kind, _, rest = ref.partition(":")
        if kind == "instance":
            from . import serving
            instance_id, _, port_text = rest.partition(":")
            port = None
            if port_text:
                if not port_text.isdigit():
                    raise ValueError(f"bad port in brain ref '{ref}'")
                port = int(port_text)
            ep = serving.find_endpoint(self.templates, self.orchestrator.db,
                                       instance_id, port=port)
            if ep is None:
                raise ValueError(
                    f"no model is being served on {instance_id}"
                    + (f" port {port}" if port is not None else ""))
            client = self.orchestrator.model_client_for(instance_id)
            if client is None:
                raise ValueError(self.orchestrator.no_connection(instance_id))
            return client, ep.model_id, ep.port
        if kind == "local":
            from .local_runners import model_in, named_now, not_running
            name, _, model = named_now(ref).partition(":")[2].partition("/")
            for engine in self._engines():
                if engine.name == name:
                    if not model:
                        raise ValueError(f"local brain ref missing model: {ref}")
                    return self._client_of(engine), model, 0
            if self.local_runners is not None:
                for ep in self.local_runners.running_endpoints():
                    if ep["name"] == name:
                        if not model:
                            raise ValueError(f"local brain ref missing model: {ref}")
                        client = self._external_client(ep["base_url"])
                        client.started_with = ep["context_length"]
                        return client, model, 0
            if model_in(ref):
                raise ValueError(not_running(model))
            raise ValueError(f"unknown local endpoint '{name}'")
        if kind == "cli":
            if rest not in CLI_ADAPTERS or rest not in self.settings.hub.cli_brains:
                raise ValueError(f"unknown cli brain '{rest}'")
            path = self._which(rest)
            if not path:
                raise ValueError(
                    f"the {rest} CLI is not installed (or not on PATH)")
            if is_batch_file(path):
                raise ValueError(
                    f"{path} is a batch file, and Manifold does not start those on "
                    f"Windows. Install the {rest} CLI as an .exe")
            return (CliBrainClient(rest, path), rest, 0)
        if kind == "api":
            provider, sep, model_override = rest.partition("/")
            if sep:
                if (not model_override
                        or any(c.isspace() or ord(c) < 32 for c in model_override)):
                    raise ValueError(
                        f"api brain ref has invalid model override: {ref}")
            for brain in self.settings.hub.api_brains:
                if brain.name == provider:
                    key = os.environ.get(brain.api_key_env, "")
                    if not key:
                        raise ValueError(
                            f"{brain.api_key_env} is not set - add it under "
                            f"Settings to use {brain.name}")
                    chosen_model = model_override if sep else brain.model
                    return (self._external_client(brain.base_url, api_key=key),
                            chosen_model, 0)
            raise ValueError(f"unknown api brain '{provider}'")
        raise ValueError(
            f"bad brain ref '{ref}' "
            f"(expected instance:/local:/api:/cli: prefix)")
