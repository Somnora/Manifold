"""Shared helpers for the Phase 119 harness tests.

A plain module, not a test file: no tests and no fixtures here (ten test
files already define their own `harness` fixture or class, so a shared one
would collide). Later stages add their helpers below.

- `make_git_repo` / `git_test`: temp repositories for the tests' OWN git
  commands, with a throwaway identity and no global or system config, so a
  developer's ~/.gitconfig can never change a result.
- `isolate_home`: points HOME at a temp dir so the harness's own git calls
  (which run with the real HOME, as in production) read no user config.
- `LocalBashConnection`: stands in for a ManagedConnection whose "remote"
  is this machine, so RemoteGpuWorkspaceAdapter and SshExecutor run for
  real against a temp directory. Linux-only tools the remote wrapper uses
  (`setsid -w`, GNU `timeout -k`, GNU `realpath -m`) get tiny Python
  shims, because macOS has none of them. Closing a process channel does NOT kill the process, exactly
  like a non-PTY SSH channel, so the executor's kill path is really tested.
- Tool contexts (stage B1, bottom of this file): `make_tool_context` builds
  the ToolContext the runtime would build for one call over any adapter,
  with callbacks recorded in a `ToolRecorder`; `tool_session`, `tool_call`,
  `remote_test_adapter`, `FakeDockerExecutor` (never runs Docker),
  `StaticModelsGateway` and `make_manifold_services` (manifold_ops over the
  conftest mocks) go with it.
- The real app (stage C, last section): `build_harness_app` is create_app
  with the conftest mocks and a FakeGateway behind the harness.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import sys
from pathlib import Path

from app.harness.workspace import DockerExecutor, ExecResult

TEST_GIT_IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@example.invalid",
                     "-c", "commit.gpgSign=false", "-c", "init.defaultBranch=main")


def _test_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def git_test(repo: Path | str, *args: str, input: bytes | None = None,
             check: bool = True) -> subprocess.CompletedProcess:
    """Run the TEST's own git command in `repo` (not the harness's)."""
    return subprocess.run(["git", *TEST_GIT_IDENTITY, *args], cwd=str(repo),
                          env=_test_git_env(), input=input, capture_output=True,
                          check=check)


def make_git_repo(path: Path, files: dict[str, str | bytes] | None = None, *,
                  commit: bool = True) -> Path:
    """A repository at `path` holding `files` (default: README.md), with
    one commit unless `commit=False`."""
    path.mkdir(parents=True, exist_ok=True)
    git_test(path, "init", "-q", "-b", "main")
    for name, content in (files if files is not None else {"README.md": "hello\n"}).items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content)
    if commit:
        git_test(path, "add", "-A")
        git_test(path, "commit", "-q", "-m", "init")
    return path


def isolate_home(monkeypatch, tmp_path: Path) -> Path:
    """Give the harness's own git calls an empty HOME for this test."""
    home = tmp_path / "isolated-home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    return home


# -- LocalBashConnection ---------------------------------------------------------------

_SETSID_SHIM = r'''
import os, sys
args = sys.argv[1:]
wait = False
while args and args[0].startswith("-"):
    if args[0] in ("-w", "--wait"):
        wait = True
    args = args[1:]
if os.getpgrp() == os.getpid():
    # util-linux setsid: a group leader cannot setsid(), so fork first.
    pid = os.fork()
    if pid == 0:
        os.setsid()
        os.execvp(args[0], args)
    if not wait:
        sys.exit(0)
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    sys.exit(code if code >= 0 else 128 - code)
os.setsid()
os.execvp(args[0], args)
'''

_TIMEOUT_SHIM = r'''
import os, signal, subprocess, sys
args = sys.argv[1:]
kill_after = None
if args and args[0] in ("-k", "--kill-after"):
    kill_after = float(args[1])
    args = args[2:]
limit = float(args[0])
child = subprocess.Popen(args[1:])
try:
    code = child.wait(timeout=limit)
except subprocess.TimeoutExpired:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    except OSError:
        child.terminate()
    try:
        child.wait(timeout=kill_after)
        sys.exit(124)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        sys.exit(137)
sys.exit(code if code >= 0 else 128 - code)
'''


_REALPATH_SHIM = r'''
import os, sys
# GNU `realpath -m [--] PATH...`: no component needs to exist.
args = [a for a in sys.argv[1:] if a not in ("-m", "--")]
for path in args:
    sys.stdout.write(os.path.realpath(path) + "\n")
'''


class _Reader:
    def __init__(self, stream, encoding):
        self._stream = stream
        self._encoding = encoding

    async def read(self, n: int = -1):
        data = await self._stream.read(n)
        return data.decode(self._encoding) if self._encoding else data


class _Writer:
    def __init__(self, stream, encoding):
        self._stream = stream
        self._encoding = encoding

    def write(self, data) -> None:
        if isinstance(data, str):
            data = data.encode(self._encoding or "utf-8")
        self._stream.write(data)

    async def drain(self) -> None:
        await self._stream.drain()

    def write_eof(self) -> None:
        if self._stream.can_write_eof():
            self._stream.write_eof()
        else:
            self._stream.close()


class _LocalProcess:
    """The asyncssh SSHClientProcess slice SshExecutor uses."""

    def __init__(self, proc: asyncio.subprocess.Process, encoding: str | None):
        self._proc = proc
        self.stdin = _Writer(proc.stdin, encoding)
        self.stdout = _Reader(proc.stdout, encoding)
        self.stderr = _Reader(proc.stderr, encoding)

    @property
    def exit_status(self) -> int | None:
        code = self._proc.returncode
        # asyncssh reports None (and an exit_signal) for a signal death.
        return None if code is None or code < 0 else code

    async def wait(self):
        await self._proc.wait()
        return self

    def close(self) -> None:
        # Like closing a non-PTY SSH channel: the remote process is NOT
        # signalled. Only stdin is closed.
        try:
            self._proc.stdin.close()
        except Exception:
            pass


def install_executable(path: Path, text: str) -> None:
    """Put an executable script at `path`, replacing any copy already there.

    It is written beside the path and renamed over it, never opened in
    place. A test that builds a second connection on the same folder
    replaces these stand-ins while a command of the first may still be
    starting one, and Linux refuses to open a file for writing while it is
    being exec'd (ETXTBSY, "Text file busy"). That failed
    test_lookups_never_raise_outcome_unknown on CI once (2026-12-20) and
    never on macOS, which has no such rule. A rename leaves the old file
    alone, so a process that is starting it finishes with the old copy."""
    new = path.with_name(f".{path.name}.new")
    new.write_text(text)
    new.chmod(0o755)
    os.replace(new, path)


class LocalBashConnection:
    """A ManagedConnection look-alike whose remote side is local bash.

    `workdir` holds the shim bin dir and the fake remote HOME (where the
    executor's pidfiles land). Records every command in `.commands`.
    """

    def __init__(self, workdir: Path):
        self.workdir = Path(workdir)
        self.home = self.workdir / "remote-home"
        self.bin = self.workdir / "remote-bin"
        self.home.mkdir(parents=True, exist_ok=True)
        self.bin.mkdir(parents=True, exist_ok=True)
        self.commands: list[str] = []
        self.connected = True
        python = shlex.quote(sys.executable)
        for name, source in (("setsid", _SETSID_SHIM), ("timeout", _TIMEOUT_SHIM),
                             ("realpath", _REALPATH_SHIM)):
            script = self.bin / f"{name}.py"
            script.write_text(source)
            install_executable(
                self.bin / name,
                f"#!/bin/sh\nexec {python} {shlex.quote(str(script))} \"$@\"\n")
        install_executable(self.bin / "python3", f"#!/bin/sh\nexec {python} \"$@\"\n")

    def env(self) -> dict[str, str]:
        path = os.pathsep.join([str(self.bin), "/opt/homebrew/bin", "/usr/local/bin",
                                "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
        return {"PATH": path, "HOME": str(self.home), "LANG": "en_US.UTF-8",
                "GIT_CONFIG_NOSYSTEM": "1", "TMPDIR": str(self.workdir)}

    # ManagedConnection surface ------------------------------------------------------
    def ssh_connection(self):
        return self if self.connected else None

    async def run(self, command: str, *, timeout: float | None = 120.0):
        if not self.connected:
            raise ConnectionError("no SSH connection (state: disconnected)")
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command, env=self.env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise ConnectionError(f"command timed out after {timeout:.0f}s")
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def create_process(self, command: str, *, encoding: str | None = "utf-8",
                             **_kwargs) -> _LocalProcess:
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command, env=self.env(),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        return _LocalProcess(proc, encoding)

    async def sftp_size(self, remote_path: str) -> int:
        return os.stat(remote_path).st_size

    async def sftp_read(self, remote_path: str, chunk_size: int = 1 << 20, *,
                        offset: int = 0, max_bytes: int | None = None):
        with open(remote_path, "rb") as handle:
            handle.seek(offset)
            remaining = max_bytes
            while remaining is None or remaining > 0:
                want = chunk_size if remaining is None else min(chunk_size, remaining)
                chunk = handle.read(want)
                if not chunk:
                    break
                if remaining is not None:
                    remaining -= len(chunk)
                yield chunk

    async def sftp_write(self, remote_path: str, chunks) -> int:
        # SFTP resolves a relative path against the login user's home.
        target = self.home / remote_path
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(target, "wb") as handle:
            async for chunk in chunks:
                handle.write(chunk)
                written += len(chunk)
        return written


# -- tool contexts (stage B1: app/harness/tools) --------------------------------------
#
# make_tool_context() builds the ToolContext the runtime would build for one
# call, over a real adapter: LocalWorkspaceAdapter on a temp repository
# (host sandbox, or a FakeDockerExecutor that never runs Docker), a
# RemoteGpuWorkspaceAdapter over LocalBashConnection, or NullWorkspace.
# Its callbacks land in a ToolRecorder so a test can read what the tool
# streamed, started, audited and asked the runtime to do after a rollback.

TOOL_TEST_SESSION_ID = "hs_tooltest001"
DEFAULT_TEST_GATED = ("gpu_spend", "shell_mutating", "shell_destructive",
                      "external_mcp_write")


class ToolRecorder:
    """Collects everything a ToolContext's callbacks receive."""

    def __init__(self) -> None:
        self.outputs: list[str] = []
        self.starts: list = []
        self.audits: list[tuple[str, dict]] = []
        self.rollbacks: list[tuple[dict, dict]] = []
        self.blocked_reason: str | None = None

    def emit(self, text: str) -> None:
        self.outputs.append(text)

    def start(self, info) -> None:
        self.starts.append(info)

    def audit(self, action: str, detail: dict) -> None:
        self.audits.append((action, dict(detail)))

    def after_rollback(self, row: dict, result: dict) -> None:
        self.rollbacks.append((row, result))

    def rollback_blocked(self) -> str | None:
        return self.blocked_reason

    def audit_rows(self, action: str) -> list[dict]:
        return [detail for name, detail in self.audits if name == action]


def tool_session(*, session_id: str = TOOL_TEST_SESSION_ID, sandbox: str = "host",
                 workspace_kind: str = "local", gated=DEFAULT_TEST_GATED,
                 created_by: str | None = "tester", **extra) -> dict:
    """A decoded session row with the fields the tools read."""
    row = {"id": session_id, "sandbox": sandbox, "workspace_kind": workspace_kind,
           "gated_classes": list(gated), "created_by": created_by,
           "spend_limit_usd": None, "instance_id": None}
    row.update(extra)
    return row


class FakeDockerExecutor(DockerExecutor):
    """A DockerExecutor that never runs Docker: it records each command and
    answers with a canned ExecResult. A LocalWorkspaceAdapter given one
    reports sandbox "docker", exactly as with the real executor."""

    def __init__(self, root, *, image: str = "python:3.12-slim", result=None):
        super().__init__(image, root, docker="/nonexistent/docker")
        self.calls: list[dict] = []
        self.result = result or ExecResult(0, "", "")

    async def run(self, argv_or_script, *, cwd, timeout, env=None, stdin=None,
                  on_output=None, on_start=None, max_output_bytes=0):
        self.calls.append({"command": argv_or_script, "cwd": cwd, "timeout": timeout})
        return self.result


def remote_test_adapter(root: Path, workdir: Path, *, instance_id: str = "i-tools"):
    """(RemoteGpuWorkspaceAdapter over LocalBashConnection, the connection).
    `workdir` must contain `root`; it is the only allowed remote root."""
    from app.harness.workspace import RemoteGpuWorkspaceAdapter, SshExecutor

    conn = LocalBashConnection(Path(workdir) / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id=instance_id,
                           session_id=TOOL_TEST_SESSION_ID)
    adapter = RemoteGpuWorkspaceAdapter(instance_id, os.path.realpath(root), executor,
                                        allowed_roots=(os.path.realpath(workdir),))
    return adapter, conn


async def make_tool_context(adapter, *, scratch_root: Path, session: dict | None = None,
                            settings=None, store=None, services=None, mcp=None,
                            mcp_specs: dict | None = None,
                            session_chain: list[str] | None = None,
                            checkpoints: tuple[bool, str | None] | None = None,
                            git_dirs: tuple[str, ...] | None = None,
                            local_detail: bool | None = None, audit=None):
    """(ToolContext, ToolRecorder) for one tool call over `adapter`.

    Checkpoint support and the git dirs are computed from the adapter (as
    the runtime does at run start) unless given."""
    from app.config import HarnessSettings
    from app.harness.checkpoints import checkpoint_support
    from app.harness.tools import ToolContext

    if session is None:
        session = tool_session(sandbox=adapter.sandbox, workspace_kind=adapter.kind)
    if checkpoints is None:
        checkpoints = await checkpoint_support(adapter)
    if git_dirs is None:
        git_dirs = await adapter.git_dirs()
    recorder = ToolRecorder()
    ctx = ToolContext(
        session=session, adapter=adapter, settings=settings or HarnessSettings(),
        scratch_root=Path(scratch_root),
        session_chain=session_chain or [session["id"]],
        checkpoints_available=checkpoints[0], checkpoints_reason=checkpoints[1],
        git_dirs=tuple(git_dirs), emit_output=recorder.emit, on_start=recorder.start,
        audit=audit or recorder.audit, store=store, services=services, mcp=mcp,
        mcp_specs=mcp_specs or {}, rollback_blocked=recorder.rollback_blocked,
        after_rollback=recorder.after_rollback,
        local_detail=(session["workspace_kind"] != "local" if local_detail is None
                      else local_detail))
    return ctx, recorder


def tool_call(name: str, arguments: dict | None, *, step_index: int = 1,
              call_id: str = "call_1", raw: str | None = None):
    """A parsed ToolCall as the runtime would build it."""
    import json

    from app.harness.tools import ToolCall

    return ToolCall(call_id=call_id, name=name, arguments=arguments,
                    raw_arguments=raw if raw is not None else json.dumps(arguments),
                    step_index=step_index)


class StaticModelsGateway:
    """The slice of the gateway manifold_ops uses: list_models()."""

    def __init__(self, models: list[dict] | None = None) -> None:
        self.models = models if models is not None else [
            {"id": "qwen3-8b", "object": "model", "owned_by": "manifold:i-test"}]

    async def list_models(self) -> list[dict]:
        return list(self.models)


REPO_TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"


def make_manifold_services(*, orchestrator, db, queue=None, templates=None,
                           gateway=None, spend_of_session=None):
    """ManifoldServices over the conftest mocks: the real Orchestrator
    (MockLambdaClient) and Database, a real SQLiteTaskQueue, the repo's
    bundled templates. spend_of_session defaults to the real
    manifold_ops.spend_for_session over the same launch rows."""
    from app.harness.tools import ManifoldServices
    from app.harness.tools.manifold_ops import spend_for_session
    from app.task_queue import SQLiteTaskQueue
    from app.templates import load_templates

    if templates is None:
        templates, _errors = load_templates(REPO_TEMPLATES_DIR)
    return ManifoldServices(
        orchestrator=orchestrator, queue=queue or SQLiteTaskQueue(db),
        templates=templates, gateway=gateway or StaticModelsGateway(), db=db,
        dispatcher=None,
        spend_of_session=spend_of_session or (
            lambda sid: spend_for_session(db, orchestrator, sid)))


# -- the runtime (stage B2: app/harness/runtime.py) ---------------------------------
#
# ScriptedModel is a ModelClient whose replies are a FIFO script. Each reply
# is streamed as whole SSE events (one string per event, ending in a blank
# line, like every chat-stream client in the codebase) and every request
# payload is recorded, so a test can check the exact bytes the runtime sent.
# FakeGateway routes to it with the real Attempt/Plan types and turns a
# ModelClientError into the gateway's own RouteError (route_error_from_upstream),
# so the runtime's retry, overflow and tool-mode paths run against real
# error objects. build_runtime() wires a HarnessRuntime for one test.

import copy
import dataclasses
import json
import math
import random
import string
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from app.gateway_middleware import estimate_tokens, sse_event
from app.gateway_router import Attempt, Plan, route_error_from_upstream
from app.model_client import ModelClient, ModelClientError

DEFAULT_SUMMARY = (
    "## Goal\nThe scripted goal.\n"
    "## Decisions and facts established\nNothing new.\n"
    "## Work done\nScripted work.\n"
    "## Current plan / next steps\nCarry on.\n"
    "## Open problems\nNone")


@dataclass
class Reply:
    """One scripted model reply.

    tool_calls: [{"name", "arguments": dict | str, "id"?}]. usage:
    "estimate" (prompt = the payload's estimate, completion = the reply's),
    a dict sent verbatim, or None (no usage chunk at all). hang: send
    nothing and wait to be cancelled; hang_after_content: stream the text
    first. cut: end without a finish chunk or [DONE]. wait_for: an
    asyncio.Event to wait on before streaming."""

    content: str | None = None
    reasoning: str | None = None
    tool_calls: list = field(default_factory=list)
    usage: object = "estimate"
    finish: str | None = None
    error: str | None = None
    status: int = 500
    hang: bool = False
    hang_after_content: bool = False
    cut: bool = False
    wait_for: object = None


def call(name: str, arguments: dict | str | None = None, *, id: str | None = None) -> dict:
    out = {"name": name, "arguments": arguments if arguments is not None else {}}
    if id is not None:
        out["id"] = id
    return out


_LETTERS = "".join(random.Random(1).choices(string.ascii_lowercase, k=100_000))


def new_text(size: int, at: int) -> str:
    """Piece number `at` of a long text that does not repeat itself. The same
    piece again and again is a model going round in circles, which the runtime
    stops (circles.py)."""
    start = at * size % len(_LETTERS)
    return (_LETTERS[start:] + _LETTERS * (size // len(_LETTERS) + 1))[:size]


def _pieces(text: str, size: int = 7) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


class ScriptedModel(ModelClient):
    """A model server that plays a script (see the section comment)."""

    def __init__(self, replies=(), *, model_id: str = "scripted-model",
                 max_model_len: int | None = None, summaries=()):
        self.replies = deque(replies)
        self.summaries = deque(summaries)
        self.model_id = model_id
        self.max_model_len = max_model_len
        self.payloads: list[dict] = []          # every chat_stream payload
        self.summary_payloads: list[dict] = []  # every chat_completion payload
        self.hanging = asyncio.Event()
        self._next_id = 0

    def push(self, *replies) -> None:
        self.replies.extend(replies)

    async def model_info(self, port: int) -> dict:
        entry = {"id": self.model_id, "object": "model"}
        if self.max_model_len is not None:
            entry["max_model_len"] = self.max_model_len
        return {"object": "list", "data": [entry]}

    def chat_stream(self, port: int, payload: dict):
        return self._stream(payload)

    @staticmethod
    def _chunk(delta: dict, finish: str | None = None) -> str:
        return sse_event({"id": "chatcmpl-scripted", "object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": delta,
                                       "finish_reason": finish}]})

    async def _stream(self, payload: dict):
        self.payloads.append(copy.deepcopy(payload))
        if not self.replies:
            raise ModelClientError("the script has no reply left", status=500)
        spec = self.replies.popleft()
        if callable(spec) and not isinstance(spec, Reply):
            spec = spec(payload)
        if spec.wait_for is not None:
            await spec.wait_for.wait()
        if spec.error is not None:
            raise ModelClientError(spec.error, status=spec.status,
                                   body=json.dumps({"error": {"message": spec.error}}))
        if spec.hang:
            self.hanging.set()
            await asyncio.Future()
        for piece in _pieces(spec.reasoning or "") if spec.reasoning else []:
            yield self._chunk({"reasoning_content": piece})
        for piece in _pieces(spec.content or "") if spec.content else []:
            yield self._chunk({"content": piece})
        if spec.hang_after_content:
            self.hanging.set()
            await asyncio.Future()
        texts = [spec.content or "", spec.reasoning or ""]
        for index, tool in enumerate(spec.tool_calls):
            arguments = tool.get("arguments", {})
            text = arguments if isinstance(arguments, str) else json.dumps(arguments)
            texts.append(text)
            call_id = tool.get("id")
            if call_id is None:
                self._next_id += 1
                call_id = f"call_s{self._next_id}"
            yield self._chunk({"tool_calls": [{"index": index, "id": call_id,
                                               "type": "function",
                                               "function": {"name": tool["name"],
                                                            "arguments": ""}}]})
            half = len(text) // 2
            for part in (text[:half], text[half:]):
                yield self._chunk({"tool_calls": [{"index": index,
                                                   "function": {"arguments": part}}]})
        if spec.cut:
            return
        finish = spec.finish or ("tool_calls" if spec.tool_calls else "stop")
        yield self._chunk({}, finish)
        usage = spec.usage
        if usage == "estimate":
            usage = {"prompt_tokens": estimate_tokens(payload),
                     "completion_tokens": max(1, math.ceil(len("".join(texts)) / 3.5))}
        if usage is not None:
            yield sse_event({"id": "chatcmpl-scripted", "object": "chat.completion.chunk",
                             "choices": [], "usage": usage})
        yield "data: [DONE]\n\n"

    async def chat_completion(self, port: int, payload: dict) -> dict:
        self.summary_payloads.append(copy.deepcopy(payload))
        spec = self.summaries.popleft() if self.summaries else Reply(content=DEFAULT_SUMMARY)
        if callable(spec) and not isinstance(spec, Reply):
            spec = spec(payload)
        if spec.error is not None:
            raise ModelClientError(spec.error, status=spec.status,
                                   body=json.dumps({"error": {"message": spec.error}}))
        body = {"id": "chatcmpl-scripted-summary", "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": spec.finish or "stop",
                             "message": {"role": "assistant", "content": spec.content}}]}
        if isinstance(spec.usage, dict):
            body["usage"] = spec.usage
        elif spec.usage == "estimate":
            body["usage"] = {"prompt_tokens": estimate_tokens(payload),
                             "completion_tokens": max(1, math.ceil(
                                 len(spec.content or "") / 3.5))}
        return body


class FakeGateway:
    """The slice of app.gateway_router.Gateway the runtime uses, over one
    ModelClient. Plans carry a real Attempt; model errors become the real
    RouteError the gateway would raise."""

    def __init__(self, model, *, kind: str = "instance", upstream_model: str | None = None,
                 instance_id: str = "i-fake", task_id: str = "t-fake", port: int = 8000):
        self.model = model
        self.kind = kind
        self.upstream_model = upstream_model or getattr(model, "model_id", "scripted-model")
        self.instance_id = instance_id
        self.task_id = task_id
        self.port = port
        self.plan_calls: list[dict] = []
        self.plan_errors: deque = deque()

    def attempt(self) -> Attempt:
        instance = self.kind == "instance"
        return Attempt(client=self.model, port=self.port,
                       upstream_model=self.upstream_model, kind=self.kind,
                       label=f"{self.kind}:{self.upstream_model}",
                       instance_id=self.instance_id if instance else None,
                       task_id=self.task_id if instance else None)

    async def plan(self, requested, *, affinity=None, principal=None, wake=False):
        self.plan_calls.append({"requested": requested, "affinity": affinity,
                                "principal": principal})
        if self.plan_errors:
            raise self.plan_errors.popleft()
        return Plan(requested=requested, attempts=[self.attempt()], how="fake")

    async def chat_stream(self, plan, payload, log=None):
        attempt = plan.attempts[0]
        body = {**payload, "model": attempt.upstream_model,
                "stream_options": {"include_usage": True}}
        body.pop("stream", None)
        stream = attempt.client.chat_stream(attempt.port, body)
        try:
            async for event in stream:
                yield event
        except ModelClientError as exc:
            raise route_error_from_upstream(exc)
        finally:
            await stream.aclose()       # as the real Gateway does

    async def chat_completion(self, plan, payload, log=None):
        attempt = plan.attempts[0]
        body = {**payload, "model": attempt.upstream_model}
        body.pop("stream", None)
        body.pop("stream_options", None)
        try:
            return await attempt.client.chat_completion(attempt.port, body)
        except ModelClientError as exc:
            raise route_error_from_upstream(exc)

    async def list_models(self) -> list[dict]:
        return [{"id": self.upstream_model, "object": "model", "owned_by": "fake"}]


class FastSleep:
    """An injectable sleep that records what it was asked for and waits a
    hundredth of that (at most 10 ms), so polls and backoffs stay fast."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        await asyncio.sleep(min(seconds / 100, 0.01))


class EventLog:
    """Records every harness event row as it is written, deltas included
    (end_turn prunes delta rows from the table later)."""

    def __init__(self, db) -> None:
        self.rows: list[tuple[str, str, dict]] = []
        original = db.add_harness_event

        def add(session_id, kind, data):
            self.rows.append((session_id, kind, copy.deepcopy(data)))
            return original(session_id, kind, data)
        db.add_harness_event = add

    def kinds(self, session_id: str | None = None) -> list[str]:
        return [kind for sid, kind, _ in self.rows if session_id in (None, sid)]

    def of(self, kind: str, session_id: str | None = None) -> list[dict]:
        return [data for sid, k, data in self.rows
                if k == kind and session_id in (None, sid)]


def build_runtime(tmp_path: Path, model=None, *, gateway=None, db=None, **overrides):
    """A HarnessRuntime for one test, with no app.

    The database lives in <tmp>/data (so a workspace under <tmp> is never
    inside the data dir), local roots are <tmp>, the sandbox is the host,
    HOME for root validation is <tmp>/home, and sleep is a FastSleep.
    Keyword overrides go to HarnessSettings when they name one of its
    fields, to Settings when they name one of its fields, and to the
    HarnessRuntime constructor otherwise. Pass db= to reuse a database (a
    simulated restart)."""
    from app.config import HarnessSettings, Settings
    from app.db import Database
    from app.harness import HarnessRuntime
    from tests.conftest import make_settings

    harness_fields = {f.name for f in dataclasses.fields(HarnessSettings)}
    settings_fields = {f.name for f in dataclasses.fields(Settings)} - {"harness"}
    harness_over = {k: overrides.pop(k) for k in list(overrides) if k in harness_fields}
    settings_over = {k: overrides.pop(k) for k in list(overrides) if k in settings_fields}
    data_dir = Path(tmp_path) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    harness = HarnessSettings(**{"local_roots": (str(tmp_path),), "local_sandbox": "host",
                                 **harness_over})
    settings = make_settings(tmp_path, **{"db_path": str(data_dir / "test.db"),
                                          "api_token": "test-token-not-real",
                                          "harness": harness, **settings_over})
    database = db or Database(settings.db_path)
    home = Path(tmp_path) / "home"
    home.mkdir(exist_ok=True)
    kwargs = {"scratch_root": data_dir / "harness-scratch", "sleep": FastSleep(),
              "home": home}
    kwargs.update(overrides)
    return HarnessRuntime(settings=settings, db=database,
                          gateway=gateway or FakeGateway(model), **kwargs)


# How long a test waits for something that normally takes well under a second.
# It should run out only when the thing never happens, not on a computer so
# busy that everything stalls (limits of 20 and 60 seconds did, on
# 2026-12-22). A long limit costs a passing test nothing.
PATIENCE_SECONDS = 120.0


async def wait_until(predicate: Callable[[], object], timeout: float = PATIENCE_SECONDS,
                     interval: float = 0.01):
    """Poll `predicate` until it returns something truthy (returned)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if loop.time() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {predicate}")
        await asyncio.sleep(interval)


async def wait_run_end(runtime, session_id: str, timeout: float = PATIENCE_SECONDS) -> dict:
    """Wait until the session has no live run; returns the session row."""
    await wait_until(lambda: not runtime.is_running(session_id), timeout=timeout)
    return runtime.db.get_harness_session(session_id)


# == the real app (stage C) ===============================================================
# The route tests drive create_app itself, so the wiring (roles, the
# lifespan's restart recovery and shutdown order, the approvals routes) is
# what runs. Only the model is scripted: the harness's gateway is swapped
# for a FakeGateway after the app is built (the runtime reads
# `harness.gateway` on every call, so nothing else needs a seam).


def build_harness_app(tmp_path: Path, model=None, *, api_token: str = "", mock: bool = False,
                      gateway=None, kind: str = "local", **harness_overrides):
    """The REAL app over the conftest mocks, its harness talking to
    `gateway` (default: a FakeGateway of `kind` over `model`).

    The database is <tmp>/data/test.db, so a second app built on the same
    tmp_path shares it (a simulated restart). Local roots are <tmp>/work
    (created here) and the sandbox is the host. `api_token` turns auth on;
    `mock=True` builds mock mode. Keyword overrides go to HarnessSettings.
    Every file the app writes stays under tmp_path. The default gateway
    kind is "local": an "instance" attempt would ask the dispatcher for
    an agent probe on an instance that does not exist."""
    from app.config import HarnessSettings
    from app.image_checker import MockImageChecker
    from app.lambda_api import MockLambdaClient
    from app.main import create_app
    from app.sidecar_client import MockSidecarClient
    from app.storage import MockStorage
    from tests.conftest import make_settings, mock_connect_fn

    tmp_path = Path(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "work").mkdir(exist_ok=True)
    harness = HarnessSettings(**{"local_roots": (str(tmp_path / "work"),),
                                 "local_sandbox": "host", **harness_overrides})
    settings = make_settings(tmp_path, db_path=str(data_dir / "test.db"),
                             api_token=api_token, harness=harness)
    storage = MockStorage()
    sidecar = MockSidecarClient()
    app = create_app(
        settings, lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: storage, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: sidecar, image_checker=MockImageChecker(),
        notification_sender=lambda title, body: None,
        custom_templates_dir=data_dir / "custom-templates",
        research_keys_path=data_dir / "research-keys.env",
        env_path=data_dir / ".env", mock=mock)
    app.state.harness.gateway = gateway or FakeGateway(model or ScriptedModel(), kind=kind)
    return app
