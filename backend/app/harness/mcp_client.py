"""External MCP servers for the agent harness (Phase 119): read the config
file, hold one connection per server, list and namespace the servers'
tools, and call them.

What it is for
--------------
An admin lists MCP servers in `mcp_servers.json` in the data dir (format in
DESIGN section 12 and docs/agent-harness.md). A harness session that
enables a server offers that server's tools to the model as
`mcp__<server>__<tool>`. This module:

- turns the file into validated `McpServerConfig`s (`load_mcp_config`, a
  pure function that never raises for a problem in the file);
- keeps at most one connection per server, opened lazily on first use and
  owned by ONE asyncio task (see `_Connection` for why);
- lists every page of a server's tools and turns them into `McpToolSpec`s
  with safe, unambiguous, length-limited names;
- calls a tool with a timeout and turns the answer into plain text;
- describes all of it, without secret values, for GET /harness/mcp-servers.

What it must never do
---------------------
- Never return, log or store an env or header VALUE. The view lists key
  names only; error texts are scrubbed of every configured value (`_redact`).
  `${VAR}` references are resolved from the environment the caller passes in,
  at load time, and the resolved values live only inside `McpServerConfig`
  fields that are excluded from its repr.
- Never decide whether a call needs a human. That is approvals.py, where
  `external_mcp_write` is a floor (owner decision 4). The tool hints a server
  reports (readOnlyHint and friends) are passed along as reported and never
  trusted here.
- Never open a connection in one task and close it in another. The SDK's
  transports are anyio task groups, and exiting one from a different task
  raises "Attempted to exit cancel scope in a different task".
- Never send the same call twice. A call is re-sent on a fresh connection
  only when the first attempt provably never left this process, or when
  the HTTP server answered 404 for the session id it gave this connection
  (per the MCP spec it did not process the request); when a request may
  have reached the server, the answer says the outcome is unknown instead
  of retrying a possibly-destructive tool.
- Never let a ping end a connection. A check (McpClientManager._answers)
  only reads the answer; a connection is closed only when the transport
  says it ended. With the HTTP transport an error status answering a ping
  would otherwise end the whole connection inside the SDK (_McpHttpClient).
- Never let the HTTP read timeout decide a call. It is longer than every
  call's own deadline (_http_timeout), so a call ends at its deadline with
  the truthful "did not answer" text, and a read timeout that still fires
  (for a request whose caller gave up) ends nothing (review round 19).
- Never let a stdio server inherit the backend's environment. The child gets
  the SDK's short safe list (HOME, LOGNAME, PATH, SHELL, TERM, USER) plus the
  `env` the admin configured, nothing else: the backend's environment holds
  the .env secrets.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import functools
import json
import logging
import math
import os
import re
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
import httpx
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError

from app.config import opens_in, search_path
from app.guides import guide
from app.harness.context_engine import (canonical_json, estimate_tokens_text,
                                        storable_value, unholdable)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- constants

# Server names: lowercase, digits and "-", no "_". The namespaced tool name is
# mcp__<server>__<tool>; with no "_" allowed in <server>, the first "__" after
# the prefix always ends the server name, whatever the tool is called.
SERVER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
NAMESPACE_PREFIX = "mcp__"

# OpenAI-style function names are limited to 64 characters and to these
# characters; several local engines enforce the same rule.
NAMESPACED_NAME_LIMIT = 64
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")

DESCRIPTION_LIMIT = 1024
DEFAULT_CALL_TIMEOUT_SECONDS = 60.0
# How long a ping that could not tell waits for a closing connection to
# finish closing before it answers "cannot tell" (_answers).
CLOSING_SETTLE_SECONDS = 0.25
MAX_CALL_TIMEOUT_SECONDS = 3600.0
CONNECT_TIMEOUT_SECONDS = 30.0
# Closing a connection: the stdio transport waits 2 s for the server to exit
# and then kills its process group; this bounds the whole thing.
STOP_GRACE_SECONDS = 10.0
# How long a connection opened earlier gets to answer a ping before its
# listing is trusted or it is reported (McpClientManager._answers).
PING_TIMEOUT_SECONDS = 5.0
# What the streamable HTTP transport makes of an HTTP 404. The SDK does not
# pass a 404 on: it makes this JSON-RPC error itself, for EVERY 404 that
# answers a request, whether or not the connection has a session id
# (mcp/client/streamable_http.py, _send_session_terminated_error, mcp 1.30).
# Only when the request carried a session id does the MCP spec give the 404
# a meaning: the server no longer has that session (it restarted, or the
# session expired) and did not process the request. Without a session id a
# 404 is just the server's answer (review round 17). See _session_ended.
HTTP_SESSION_TERMINATED = (32600, "Session terminated")
# A server whose cursors never end would otherwise keep us listing forever.
MAX_TOOL_PAGES = 100
CONFIG_MAX_BYTES = 1_000_000

# Plain http is only acceptable when the traffic never leaves this machine.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# connect/write/pool 30 s; read 300 s because streamable HTTP holds an SSE
# stream open while a tool runs. Same numbers as the SDK's own default client.
# This is the floor: a server whose calls may run longer gets a longer read
# timeout (_http_timeout).
HTTP_TIMEOUT = httpx.Timeout(30, read=300)
# How much longer than a call's own deadline the HTTP read timeout is, so the
# call's deadline always expires first (review round 19).
HTTP_READ_MARGIN_SECONDS = 30.0

REDACTED = "[redacted]"
# Values shorter than this are not scrubbed from texts: redacting "1" or
# "true" everywhere would wreck tool output and protect nothing.
_REDACT_MIN_CHARS = 8

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# RFC 9110 token characters.
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_PLACEHOLDER_RE = re.compile(r"\$\{([^}]*)\}")

_ALLOWED_FIELDS = (
    "type", "command", "args", "env", "cwd", "url", "headers",
    "auto_approve", "enabled", "operators", "call_timeout_seconds",
)
_HTTP_TYPES = ("http", "streamable-http")

_HINT_KEYS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


def _default_input_schema() -> dict:
    # A fresh dict each time: schemas end up inside frozen session prefixes,
    # and a shared mutable default would let one caller change another's.
    return {"type": "object", "properties": {}}


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class McpServerConfig:
    """One entry of mcp_servers.json, validated.

    `valid=False` entries are kept (with `error`) so the admin view can say
    what is wrong; they are never connected. The resolved secret-bearing
    fields (`env`, `headers`, `url`, `args`, `cwd`) are left out of repr so a
    stray log line cannot print them.
    """

    name: str
    valid: bool
    error: str | None
    transport: str | None          # "stdio" | "http"; None when it could not be decided
    enabled: bool
    operators: bool                # DESIGN 20.6: operators may use/approve it only when true
    auto_approve: tuple[str, ...]  # the server's own tool names, exact match; read again at every call
    call_timeout_seconds: float | None  # None: the manager's default applies
    command: str | None
    env_keys: tuple[str, ...]
    header_keys: tuple[str, ...]
    args: tuple[str, ...] = field(default=(), repr=False)
    cwd: str | None = field(default=None, repr=False)
    url: str | None = field(default=None, repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    # What _redact scrubs. `secrets`: every configured value, for texts that
    # describe a failure. `output_secrets`: header values and ${VAR} values
    # only, for a tool's own output (see _redact_output for why the split).
    secrets: tuple[str, ...] = field(default=(), repr=False, compare=False)
    output_secrets: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @property
    def url_origin(self) -> str | None:
        """scheme://host[:port] only: no path, query or credentials, which
        is where tokens hide in URLs."""
        if not self.url:
            return None
        parts = urlsplit(self.url)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}"

    def public(self) -> dict:
        """The admin view of this entry: names and flags, never values."""
        return {
            "name": self.name,
            "transport": self.transport,
            "valid": self.valid,
            "error": self.error,
            "enabled": self.enabled,
            "operators": self.operators,
            "command": self.command,
            "url_origin": self.url_origin if self.valid else None,
            "env_keys": list(self.env_keys),
            "header_keys": list(self.header_keys),
            "auto_approve": list(self.auto_approve),
        }


def _same_connection(a: McpServerConfig, b: McpServerConfig) -> bool:
    """Whether two versions of one entry describe the same connection.

    `auto_approve` and `operators` are policy, read from the file again at
    every call, and a stdio server's `call_timeout_seconds` is applied per
    call: an edit to one of them needs no reconnect, and reconnecting would
    cut the calls other sessions are running on the server (review round
    26). An HTTP server's timeout sizes the transport's read timeout, so
    there it is part of the connection."""
    def transport_only(cfg: McpServerConfig) -> McpServerConfig:
        changes: dict = {"auto_approve": (), "operators": False}
        if cfg.transport == "stdio":
            changes["call_timeout_seconds"] = None
        return replace(cfg, **changes)
    return transport_only(a) == transport_only(b)


@dataclass(frozen=True)
class McpConfig:
    """The whole file. `config_error` is set when the file exists but could
    not be read or is not the expected shape; the backend still boots."""

    path: str | None
    servers: tuple[McpServerConfig, ...]
    config_error: str | None

    def get(self, name: str) -> McpServerConfig | None:
        for server in self.servers:
            if server.name == name:
                return server
        return None


def mcp_config_path(db_path: str, filename: str) -> Path:
    """Where the config lives: `filename` resolved against the directory of
    the database (the data dir). An absolute `filename` is used as is."""
    candidate = Path(filename).expanduser()
    if candidate.is_absolute():
        return candidate
    return Path(db_path).expanduser().parent / candidate


class _DupDict(dict):
    """A JSON object that remembers keys it saw more than once, so a server
    defined twice is reported instead of the first copy silently losing."""

    duplicate_keys: tuple[str, ...] = ()


def _object_pairs(pairs: list[tuple[str, Any]]) -> _DupDict:
    out = _DupDict()
    dups: list[str] = []
    for key, value in pairs:
        if key in out and key not in dups:
            dups.append(key)
        out[key] = value
    out.duplicate_keys = tuple(dups)
    return out


def load_mcp_config(source: str | os.PathLike, environ: Mapping[str, str]) -> McpConfig:
    """Parse and validate an MCP servers config. Never raises for content.

    `source` is either the config TEXT or a PATH to the file:
    - a path-like object (pathlib.Path) is always a path;
    - a str whose first non-blank character is "{" or "[" is JSON text;
    - any other str is a path.

    A missing file means "no servers" (config_error None). An unreadable file,
    invalid JSON, or the wrong top-level shape gives config_error and no
    servers. A bad ENTRY gives that entry valid=False with an error, and the
    other entries still load.

    `environ` supplies `${VAR}` references in env and header values. Only the
    names of missing variables ever appear in an error, never a value.
    """
    path: str | None = None
    if isinstance(source, str) and source.lstrip()[:1] in ("{", "["):
        text = source
    else:
        file = Path(source).expanduser()
        path = str(file)
        try:
            size = file.stat().st_size
        except FileNotFoundError:
            return McpConfig(path=path, servers=(), config_error=None)
        except OSError as exc:
            return _config_error(path, f"could not read the file: {exc.strerror or type(exc).__name__}")
        if size > CONFIG_MAX_BYTES:
            return _config_error(path, f"the file is {size} bytes; the limit is {CONFIG_MAX_BYTES}")
        try:
            text = file.read_bytes().decode("utf-8")
        except OSError as exc:
            return _config_error(path, f"could not read the file: {exc.strerror or type(exc).__name__}")
        except UnicodeDecodeError:
            return _config_error(path, "the file is not UTF-8 text")

    # Python refuses to convert an integer of more than 4,300 digits with a
    # plain ValueError, which used to escape this function (review round 6,
    # same class as conf12). The hook only NOTES such a number, so the
    # decoder reads on and a syntax error after it is still reported as
    # invalid JSON: validity first (review round 7, same class as conf3).
    unreadable_number = False

    def integer(digits: str):
        nonlocal unreadable_number
        try:
            return int(digits)
        except ValueError:
            unreadable_number = True
            return None             # never used: the file is refused below

    from app.safe_json import safe_json_loads

    try:
        data = safe_json_loads(text, object_pairs_hook=_object_pairs, parse_int=integer)
    except json.JSONDecodeError as exc:
        # exc.msg/lineno/colno describe the position only; the document
        # itself (which may hold literal values) is not echoed.
        return _config_error(path, f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}")
    except RecursionError:
        # The decoder stopped part way, so whether the file is valid JSON
        # is not known; this used to say "invalid JSON" either way.
        return _config_error(path, "it is nested too deeply to read, so whether it is "
                                   "valid JSON is not known")
    if unreadable_number:
        return _config_error(path, "a number in it has more digits than can be read")

    if not isinstance(data, dict):
        return _config_error(path, 'the top level must be a JSON object with an "mcpServers" object')
    entries = data.get("mcpServers")
    if not isinstance(entries, dict):
        return _config_error(path, 'no "mcpServers" object in the file')

    duplicates = set(getattr(entries, "duplicate_keys", ()))
    servers = tuple(
        _parse_server(name, raw, environ, duplicated=name in duplicates)
        for name, raw in entries.items()
    )
    return McpConfig(path=path, servers=servers, config_error=None)


def _config_error(path: str | None, error: str) -> McpConfig:
    return McpConfig(path=path, servers=(), config_error=error)


def _invalid_entry(name: str, error: str) -> McpServerConfig:
    return McpServerConfig(
        name=name, valid=False, error=error, transport=None, enabled=True,
        operators=False, auto_approve=(), call_timeout_seconds=None,
        command=None, env_keys=(), header_keys=(),
    )


def _resolve_placeholders(value: str, environ: Mapping[str, str], problems: list[str],
                          where: str, substituted: list[str]) -> str:
    """Replace ${VAR} with environ[VAR]. Problems name the variable, never
    its value. Each substituted value is appended to `substituted`: a value
    pulled in with ${VAR} is treated as a secret wherever it shows up."""

    def substitute(match: re.Match) -> str:
        var = match.group(1)
        if not _ENV_KEY_RE.fullmatch(var):     # fullmatch: "$" matches before a final newline
            problems.append(f"malformed placeholder in {where}")
            return ""
        if var not in environ:
            problems.append(f"missing env var {var}")
            return ""
        resolved = environ[var]
        if resolved == "":
            problems.append(f"env var {var} is empty")
        substituted.append(resolved)
        return resolved

    resolved = _PLACEHOLDER_RE.sub(substitute, value)
    if "${" in _PLACEHOLDER_RE.sub("", value):
        problems.append(f"malformed placeholder in {where} (a '${{' without a closing '}}')")
    return resolved


def _string_map(raw: Any, what: str, key_re: re.Pattern, environ: Mapping[str, str],
                problems: list[str], secrets: list[str],
                output_secrets: list[str]) -> tuple[dict[str, str], tuple[str, ...]]:
    """env / headers: a JSON object of str -> str, placeholders resolved.
    Returns (resolved map, key names). Errors name keys, never values.

    Every value goes on `secrets`. Header values and ${VAR} values also go
    on `output_secrets`; a literal env value does not (see _redact_output).
    """
    if raw is None:
        return {}, ()
    if not isinstance(raw, dict):
        problems.append(f"{what} must be an object of names to strings")
        return {}, ()
    keys = tuple(raw.keys())
    resolved: dict[str, str] = {}
    for key, value in raw.items():
        if not key_re.fullmatch(key):
            problems.append(f"{what} has an invalid name {key[:64]!r}")
            continue
        if not isinstance(value, str):
            problems.append(f"{what} {key}: the value must be a string")
            continue
        out = _resolve_placeholders(value, environ, problems, f"{what} {key}", output_secrets)
        if what == "headers" and ("\r" in out or "\n" in out):
            problems.append(f"headers {key}: the value contains a line break")
            continue
        resolved[key] = out
        secrets.extend((value, out))
        if what == "headers":
            output_secrets.extend((value, out))
    return resolved, keys


def _check_no_placeholder(value: str | None, where: str, problems: list[str]) -> None:
    if value is not None and "${" in value:
        problems.append(f"${{VAR}} references are only resolved in env and headers (found one in {where})")


def _parse_server(name: str, raw: Any, environ: Mapping[str, str], *, duplicated: bool) -> McpServerConfig:
    """Validate one entry. Collects every problem rather than stopping at the
    first, so one edit can fix them all."""
    problems: list[str] = []
    secrets: list[str] = []
    output_secrets: list[str] = []

    if not SERVER_NAME_RE.fullmatch(name):
        problems.append(
            f"invalid server name {name[:64]!r}: use 1 to 32 lowercase letters, digits or '-', "
            "starting with a letter or digit (no '_', so mcp__<server>__<tool> stays unambiguous)"
        )
    if duplicated:
        problems.append("this server is defined more than once in the file")
    if not isinstance(raw, dict):
        problems.append("the entry must be a JSON object")
        return _invalid_entry(name, "; ".join(problems))

    unknown = sorted(set(raw) - set(_ALLOWED_FIELDS))
    if unknown:
        # A typo such as "enable" or "autoApprove" must not be silently ignored.
        problems.append(
            f"unknown field(s): {', '.join(k[:40] for k in unknown)} (allowed: {', '.join(_ALLOWED_FIELDS)})"
        )

    command = raw.get("command")
    url = raw.get("url")
    has_command = command is not None
    has_url = url is not None
    transport: str | None = None
    if has_command and has_url:
        problems.append("set exactly one of command (stdio) or url (streamable HTTP), not both")
    elif not has_command and not has_url:
        problems.append("set exactly one of command (stdio) or url (streamable HTTP)")
    else:
        transport = "stdio" if has_command else "http"

    declared = raw.get("type")
    if declared is not None:
        if declared == "stdio" and transport == "http":
            problems.append('type "stdio" needs command, not url')
        elif declared in _HTTP_TYPES and transport == "stdio":
            problems.append(f'type "{declared}" needs url, not command')
        elif declared != "stdio" and declared not in _HTTP_TYPES:
            problems.append(f'unsupported type {str(declared)[:40]!r}: use "stdio" or "http" (streamable HTTP)')

    if has_command and (not isinstance(command, str) or not command.strip()):
        problems.append("command must be a non-empty string")
        command = None
    _check_no_placeholder(command if isinstance(command, str) else None, "command", problems)

    args_raw = raw.get("args", [])
    args: tuple[str, ...] = ()
    if args_raw is None:
        args_raw = []
    if not isinstance(args_raw, list) or not all(isinstance(a, str) for a in args_raw):
        problems.append("args must be a list of strings")
    else:
        args = tuple(args_raw)
        for arg in args:
            _check_no_placeholder(arg, "args", problems)
        if args and transport == "http":
            problems.append("args only apply to a stdio server (command)")

    cwd = raw.get("cwd")
    if cwd is not None:
        if not isinstance(cwd, str) or not cwd.strip():
            problems.append("cwd must be a string path or null")
            cwd = None
        else:
            _check_no_placeholder(cwd, "cwd", problems)
            cwd = os.path.expanduser(cwd)
            if not os.path.isabs(cwd):
                # Relative to what? The backend's own working directory is an
                # accident of how it was started.
                problems.append("cwd must be an absolute path")
            if transport == "http":
                problems.append("cwd only applies to a stdio server (command)")

    if has_url:
        if not isinstance(url, str) or not url.strip():
            problems.append("url must be a non-empty string")
            url = None
        else:
            _check_no_placeholder(url, "url", problems)
            url_problems = _url_problems(url)
            problems.extend(url_problems)
            secrets.append(url)
            if not url_problems:
                # A token in a query string is a credential even in tool
                # output. (Read only once the URL is known to parse:
                # urlsplit raises on some malformed URLs, and this function
                # must never raise.)
                query = urlsplit(url).query
                if query:
                    output_secrets.append(query)
                    output_secrets.extend(part.partition("=")[2] for part in query.split("&"))

    env, env_keys = _string_map(raw.get("env"), "env", _ENV_KEY_RE, environ, problems,
                                secrets, output_secrets)
    headers, header_keys = _string_map(raw.get("headers"), "headers", _HEADER_NAME_RE, environ, problems,
                                       secrets, output_secrets)
    if env_keys and transport == "http":
        problems.append("env only applies to a stdio server; use headers for an http server")
    if header_keys and transport == "stdio":
        problems.append("headers only apply to an http server (url)")

    auto_raw = raw.get("auto_approve", [])
    auto_approve: tuple[str, ...] = ()
    if auto_raw is None:
        auto_raw = []
    if not isinstance(auto_raw, list) or not all(isinstance(t, str) and t for t in auto_raw):
        problems.append("auto_approve must be a list of tool names")
    else:
        auto_approve = tuple(auto_raw)

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        problems.append("enabled must be true or false")
        enabled = False

    # Fail closed: anything but a literal JSON true keeps the server admin-only.
    operators = raw.get("operators", False)
    if not isinstance(operators, bool):
        problems.append("operators must be true or false")
        operators = False

    timeout = raw.get("call_timeout_seconds")
    call_timeout: float | None = None
    if timeout is not None:
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 < timeout <= MAX_CALL_TIMEOUT_SECONDS):
            problems.append(f"call_timeout_seconds must be a number above 0 and at most {MAX_CALL_TIMEOUT_SECONDS:g}")
        else:
            call_timeout = float(timeout)

    valid = not problems
    redact_list = _redaction_list([*secrets, *output_secrets])
    return McpServerConfig(
        name=name,
        valid=valid,
        error=None if valid else _redact_text("; ".join(problems), redact_list),
        transport=transport,
        enabled=enabled,
        operators=operators,
        auto_approve=auto_approve,
        call_timeout_seconds=call_timeout,
        command=command if transport == "stdio" else None,
        env_keys=env_keys,
        header_keys=header_keys,
        # The resolved values are only kept for a config that will actually
        # be used; an invalid entry carries none.
        args=args if valid else (),
        cwd=cwd if valid else None,
        url=url if valid else None,
        env=env if valid else {},
        headers=headers if valid else {},
        secrets=redact_list,
        output_secrets=_redaction_list(output_secrets),
    )


def _url_problems(url: str) -> list[str]:
    try:
        parts = urlsplit(url)  # raises ValueError for e.g. "https://[::1"
        _ = parts.port         # raises ValueError for a bad port
    except ValueError:
        return ["url is not a valid URL"]
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    problems = []
    if scheme not in ("http", "https"):
        problems.append("url must start with https:// (or http:// to localhost)")
    if not host:
        problems.append("url has no host")
    if parts.username is not None or parts.password is not None:
        problems.append("url must not carry credentials; put them in headers with a ${VAR} reference")
    if scheme == "http" and host and host not in LOCAL_HOSTS:
        problems.append(f"plain http is only allowed to localhost (127.0.0.1, ::1); use https for {host}")
    return problems


def _redaction_list(values: Iterable[str]) -> tuple[str, ...]:
    """Every configured value and every whitespace-separated piece of one
    ("Bearer <token>" -> the token alone too), longest first so a long value
    is scrubbed before a shorter value inside it."""
    found: set[str] = set()
    for value in values:
        if len(value) >= _REDACT_MIN_CHARS:
            found.add(value)
        for piece in value.split():
            if len(piece) >= _REDACT_MIN_CHARS:
                found.add(piece)
    return tuple(sorted(found, key=len, reverse=True))


def _redact_text(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, REDACTED)
    return text


def _redact(text: str, config: McpServerConfig) -> str:
    """For texts that describe a failure (exceptions, connect errors, server
    error messages): every configured value is scrubbed. Libraries love to
    put URLs, headers and arguments into their error messages."""
    return _redact_text(text, config.secrets)


def _redact_output(text: str, config: McpServerConfig) -> str:
    """For a tool's own output: header values, URL query values and values
    pulled in with ${VAR} are scrubbed (credentials by any reading), but a
    literal env value is not. A stdio server's literal env is mostly paths
    and settings it was handed on purpose; scrubbing them would turn every
    path in a filesystem server's answer into "[redacted]"."""
    return _redact_text(text, config.output_secrets)


# ------------------------------------------------------------- tool specs


@dataclass(frozen=True)
class McpToolSpec:
    """One server tool, as the harness offers it to the model."""

    server: str
    name: str                 # the server's own tool name (what call() sends)
    namespaced: str           # mcp__<server>__<sanitized name> (what the model sees)
    description: str
    input_schema: dict
    hints: dict               # as the server reported them; untrusted; absent = not reported
    auto_approved: bool       # name is listed under the server's auto_approve
    # Set only by the runtime, for a frozen tool whose own name it could not
    # recover after a restart or in a fork: why. Such a tool is never called
    # (its calls are refused with this text), because `name` would be a guess.
    unresolved: str | None = None

    def view(self) -> dict:
        return {
            "name": self.name,
            "namespaced": self.namespaced,
            "description": self.description,
            "hints": dict(self.hints),
            "auto_approved": self.auto_approved,
        }


def _tokens_of(spec: McpToolSpec) -> int:
    """About how many tokens this tool adds to every request of a session."""
    return estimate_tokens_text(canonical_json({"type": "function", "function": {
        "name": spec.namespaced, "description": spec.description,
        "parameters": spec.input_schema}}))


def sanitize_tool_name(name: str) -> str:
    """Anything outside [A-Za-z0-9_-] becomes "_" (MCP allows "." and others
    that function-calling APIs reject)."""
    return _UNSAFE_NAME_CHARS.sub("_", name)


def namespaced_tool_name(server: str, tool: str) -> str:
    return f"{NAMESPACE_PREFIX}{server}__{sanitize_tool_name(tool)}"


def parse_namespaced(name: str) -> tuple[str, str] | None:
    """mcp__<server>__<sanitized tool> -> (server, sanitized tool), or None.
    Unambiguous because server names cannot contain "_"."""
    if not name.startswith(NAMESPACE_PREFIX):
        return None
    server, sep, tool = name[len(NAMESPACE_PREFIX):].partition("__")
    if not sep or not tool or not SERVER_NAME_RE.fullmatch(server):
        return None
    return server, tool


def auto_approve_keys(specs: Iterable[McpToolSpec]) -> set[str]:
    """The "<server>__<sanitized tool>" set approvals.required_class takes as
    ctx["mcp_auto_approve"]."""
    return {spec.namespaced[len(NAMESPACE_PREFIX):] for spec in specs if spec.auto_approved}


def _hints(tool: types.Tool) -> dict:
    annotations = tool.annotations
    if annotations is None:
        return {}
    out = {}
    for key in _HINT_KEYS:
        value = getattr(annotations, key, None)
        if isinstance(value, bool):
            out[key] = value
    return out


def _unsendable(args: dict) -> str | None:
    """Why these arguments cannot be written as the JSON request an MCP
    server reads, or None. The request is strict UTF-8 JSON: it cannot hold
    NaN or an infinity, a lone surrogate (text that is not valid Unicode,
    such as a file name that is not UTF-8), or nesting too deep to write."""
    problem = unholdable(args)
    if problem is not None:
        return problem
    try:
        json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError:
        return "text that is not valid Unicode, which an MCP request cannot carry"
    except (TypeError, ValueError):
        return "a value JSON cannot write"
    return None


def unsendable_arguments(args: dict) -> str | None:
    """_unsendable, for the tool adapter: it refuses such a call before a
    human is asked to approve something that could never be sent."""
    return _unsendable(args)


def _input_schema(tool: types.Tool) -> tuple[dict | None, str | None]:
    schema = tool.inputSchema
    if not isinstance(schema, dict) or not schema:
        return _default_input_schema(), None
    # The schema is sent to the model with every request of every session
    # that uses this server, exactly as it is frozen at creation, so it must
    # be a value strict JSON can write. The SDK's reader turns 1e999,
    # Infinity and NaN in a tools/list answer into float inf or nan, and
    # Python's json.dumps writes those back unless told not to; one such
    # schema was frozen into a session and every model request of that
    # session then failed (review round 5, conf12). Checked without
    # recursion, so a schema nested absurdly deep is a reason too, never a
    # RecursionError.
    problem = unholdable(schema)
    if problem is not None:
        return None, f"its input schema holds {problem}"
    try:
        # A deep copy that also proves the schema is plain JSON.
        schema = json.loads(json.dumps(schema, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        return None, "its input schema is not plain JSON"
    declared = schema.get("type")
    if declared is None:
        schema["type"] = "object"
    elif declared != "object":
        return None, f"its input schema is type {str(declared)[:20]!r}, not an object"
    return schema, None


def build_tool_specs(config: McpServerConfig, tools: Iterable[types.Tool]) -> tuple[list[McpToolSpec], list[dict]]:
    """Pure: a server's listed tools -> (offered specs sorted by namespaced
    name, skipped [{name, reason}]).

    Collisions (two tools that sanitize to the same name): a tool whose own
    name is already clean wins; when none is, all are skipped, because which
    one the model would reach would depend on the server's listing order.
    """
    candidates: list[tuple[types.Tool, str]] = []
    skipped: list[dict] = []
    for tool in tools:
        if not tool.name:
            skipped.append({"name": tool.name, "reason": "the server listed a tool with an empty name"})
            continue
        namespaced = namespaced_tool_name(config.name, tool.name)
        if len(namespaced) > NAMESPACED_NAME_LIMIT:
            skipped.append({
                "name": tool.name,
                "reason": f"{namespaced} is {len(namespaced)} characters; the limit is {NAMESPACED_NAME_LIMIT}",
            })
            continue
        candidates.append((tool, namespaced))

    groups: dict[str, list[types.Tool]] = {}
    for tool, namespaced in candidates:
        groups.setdefault(namespaced, []).append(tool)

    specs: list[McpToolSpec] = []
    for namespaced, members in groups.items():
        keep: types.Tool | None = None
        if len({t.name for t in members}) == 1:
            # One tool (or one tool the server listed twice): no ambiguity.
            keep = members[0]
        else:
            clean = [t for t in members if sanitize_tool_name(t.name) == t.name]
            if clean:
                keep = clean[0]
        if len(members) > 1:
            for tool in members:
                if tool is keep:
                    continue
                if keep is not None and tool.name == keep.name:
                    reason = "the server listed this tool more than once"
                else:
                    others = ", ".join(repr(t.name) for t in members if t is not tool)
                    reason = f"its name {namespaced} collides with {others}"
                skipped.append({"name": tool.name, "reason": reason})
        if keep is None:
            continue
        schema, problem = _input_schema(keep)
        if schema is None:
            skipped.append({"name": keep.name, "reason": problem})
            continue
        description = keep.description or ""
        if len(description) > DESCRIPTION_LIMIT:
            description = description[: DESCRIPTION_LIMIT - 3] + "..."
        specs.append(McpToolSpec(
            server=config.name,
            name=keep.name,
            namespaced=namespaced,
            description=description,
            input_schema=schema,
            hints=_hints(keep),
            auto_approved=keep.name in config.auto_approve,
        ))
    specs.sort(key=lambda s: s.namespaced)
    return specs, skipped


# ------------------------------------------------------------- call results


@dataclass(frozen=True)
class McpCallResult:
    """What a call produced. `text` starts with "Error: " whenever ok is
    False. `content_summary` describes each content block for events and
    the UI (sizes and types, not the bytes)."""

    ok: bool
    text: str
    content_summary: list[dict]
    # None on success; otherwise one of: tool_error, timeout, connection_lost,
    # not_connected, not_configured, unknown_tool, bad_arguments, protocol,
    # internal. (invalid_result, a result that failed its output schema, is
    # no longer produced: output schemas are not checked, _SafeClientSession.)
    error_kind: str | None = None


def _decoded_size(data: str) -> int | None:
    try:
        return len(base64.b64decode(data, validate=True))
    except (binascii.Error, ValueError):
        return None


def _size_text(size: int | None) -> str:
    return f"{size} bytes" if size is not None else "size unknown"


def render_call_result(result: types.CallToolResult) -> tuple[str, list[dict]]:
    """Pure: content blocks -> (text for the model, summary).

    Text blocks are joined as they are. Binary blocks become a one-line
    description; their bytes never reach the model's context. The text of an
    embedded TEXT resource is kept (it is often the whole answer, e.g. a
    file's contents) under a `[resource: uri]` line.
    """
    parts: list[str] = []
    summary: list[dict] = []
    for block in result.content:
        if isinstance(block, types.TextContent):
            parts.append(block.text)
            summary.append({"type": "text", "chars": len(block.text)})
        elif isinstance(block, (types.ImageContent, types.AudioContent)):
            label = "image" if isinstance(block, types.ImageContent) else "audio"
            size = _decoded_size(block.data)
            parts.append(f"[{label}: {block.mimeType}, {_size_text(size)}]")
            summary.append({"type": label, "mime_type": block.mimeType, "bytes": size})
        elif isinstance(block, types.EmbeddedResource):
            resource = block.resource
            uri = str(resource.uri)
            if isinstance(resource, types.TextResourceContents):
                parts.append(f"[resource: {uri}]\n{resource.text}")
                summary.append({"type": "resource", "uri": uri, "mime_type": resource.mimeType,
                                "chars": len(resource.text)})
            else:
                size = _decoded_size(getattr(resource, "blob", ""))
                mime = resource.mimeType or "unknown type"
                parts.append(f"[resource: {uri}, {mime}, {_size_text(size)}]")
                summary.append({"type": "resource", "uri": uri, "mime_type": resource.mimeType, "bytes": size})
        elif isinstance(block, types.ResourceLink):
            uri = str(block.uri)
            parts.append(f"[resource: {uri}]")
            summary.append({"type": "resource_link", "uri": uri, "name": block.name})
        else:
            kind = getattr(block, "type", None)
            parts.append(f"[{kind or 'unknown'} content]")
            summary.append({"type": kind})
    if not result.content and result.structuredContent is not None:
        # storable_value first: the server's own JSON can nest deeper than
        # json.dumps survives or hold an integer it cannot write, and this
        # function must not raise after the tool has run (the caller would
        # report "whether the tool ran is unknown"). NaN is written as the
        # text "nan".
        structured = json.dumps(storable_value(result.structuredContent),
                                ensure_ascii=False, sort_keys=True)
        parts.append(structured)
        summary.append({"type": "structured", "chars": len(structured)})
    return "\n".join(parts), summary


def interrupted_call_text(server: str, *, dispatched: bool = True) -> str:
    """The synthetic tool result for an MCP call the user interrupted
    (DESIGN 20.11).

    The SDK sends the server no cancel, and nothing could confirm a remote
    stop anyway, so this never claims the call stopped. It also does not
    claim the request certainly arrived: `on_dispatch` fires just BEFORE the
    request is handed to the connection, and an interrupt in between can
    still keep it from leaving. "May" is the strongest true word.

    Pass dispatched=False only when the call was cancelled before
    `on_dispatch` fired (for example while still connecting): then the tool
    certainly did not run.
    """
    if not dispatched:
        return f"Interrupted by the user before the request was sent to {server}; the tool did not run."
    return (
        "Interrupted by the user while running. Manifold stopped waiting for the answer, "
        f"but the request may already have reached {server}, and it may still complete there. "
        "Check before relying on it or retrying it."
    )


# --------------------------------------------------------------- connector


# The SDK's ping body is about 50 bytes ({"method":"ping","jsonrpc":"2.0","id":N}).
# A longer body is not a ping, and is not parsed at all.
_PING_BODY_MAX_BYTES = 256


def _ping_request_id(request: httpx.Request) -> Any:
    """The JSON-RPC id when `request` is an MCP ping posted by the SDK, else
    None. The SDK posts each message as its own small JSON object."""
    if request.method != "POST":
        return None
    try:
        content = request.content
    except httpx.RequestNotRead:
        return None
    if len(content) > _PING_BODY_MAX_BYTES:
        return None
    try:
        body = json.loads(content)
    except ValueError:
        return None
    if isinstance(body, dict) and body.get("method") == "ping" and "id" in body:
        return body["id"]
    return None


# Statuses a gateway or reverse proxy answers with when the server behind it
# could not be reached or did not answer (RFC 9110 15.6.3-15.6.5).
_GATEWAY_STATUSES = frozenset({502, 503, 504})


class _McpHttpClient(httpx.AsyncClient):
    """The httpx client under the streamable HTTP transport. It changes two
    things, so that a ping, or a read timeout, never ends the connection
    (review rounds 16 and 19).

    Why it is needed: the SDK (mcp 1.30) posts each request from a task in
    its transport's task group and calls raise_for_status() there. Any HTTP
    status other than 2xx or 404, or a network error, therefore fails
    the task group, which ends the whole connection and cuts every call
    running on it.

    For any request, a read timeout (no answer within the read timeout) is
    handed to the SDK as 202, the way a server acknowledges a message it
    will not answer. The request then simply gets no answer, and waits out
    its own deadline: a call reports "did not answer within N s ... it may
    still complete there", which is the truth. The read timeout is longer
    than every call's deadline (_http_timeout), so it only fires for a
    request whose caller has already given up, such as a call that timed
    out while the server is still running it (review round 19).

    For the pings McpClientManager._answers sends:
    - a network error, or 502/503/504, means no answer: a gateway or proxy
      saying the server behind it could not be reached. It is handed to the
      SDK as 202, so the ping gets no answer and _answers reports "cannot
      tell" (review round 19).
    - any other HTTP error status (400, 500, ...) is an answer: the server
      is there. It is handed to the SDK as a JSON-RPC error answer, which
      _answers reads as "answered".
    - 2xx and 404 are passed on unchanged: the SDK turns a 404 into
      HTTP_SESSION_TERMINATED, which the manager reads (_session_ended).

    Any other error on any other request is passed on untouched. A
    tools/call is never rewritten into an error answer: an error status may
    come after the tool ran, so that would claim the server refused it."""

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        try:
            response = await super().send(request, **kwargs)
        except httpx.ReadTimeout:
            return httpx.Response(202, request=request)
        except httpx.TransportError:
            if _ping_request_id(request) is None:
                raise
            return httpx.Response(202, request=request)
        if response.is_success or response.status_code == 404:
            return response
        ping_id = _ping_request_id(request)
        if ping_id is None:
            with contextlib.suppress(Exception):    # it may say why: see _refused
                async with asyncio.timeout(2):
                    await response.aread()
            return response
        if response.status_code in _GATEWAY_STATUSES:
            await response.aclose()
            return httpx.Response(202, request=request)
        status = response.status_code
        await response.aclose()
        return httpx.Response(200, request=request, json={
            "jsonrpc": "2.0", "id": ping_id,
            "error": {"code": types.INTERNAL_ERROR,
                      "message": f"the server answered the ping with HTTP {status}"},
        })


class _SafeClientSession(ClientSession):
    """The ClientSession both transports use: it never checks a tool result
    against the outputSchema the server listed (review round 21).

    The SDK checks every successful result with jsonschema, on the event
    loop, so an untrusted schema's regex patterns and $ref cycles could
    freeze the whole backend (routes, dispatcher, idle reaper, budget
    guards). Before mcp 1.30 it was worse: jsonschema also fetched any $ref
    it could not resolve locally, for file:// as well as http:// URLs, so a
    server could make the backend read a local file into the result the
    model reads.

    So the check is skipped, not made safer. The MCP spec makes it a
    SHOULD, and the result is untrusted server output either way: the
    model reads it as the server sent it. Nothing else in Manifold
    resolves a schema a server sent."""

    async def _validate_tool_result(self, name: str, result: types.CallToolResult) -> None:
        return None


class _HttpClientSession(_SafeClientSession):
    """A ClientSession over the streamable HTTP transport that can tell
    whether the server gave this connection a session id (review round 17).
    The SDK reads the id from the initialize answer and never changes it
    afterwards, so with an id every later request carried it, and without
    one none did."""

    def __init__(self, *args: Any, get_session_id: Callable[[], str | None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._get_session_id = get_session_id

    def has_session_id(self) -> bool:
        return bool(self._get_session_id())


Connector = Callable[[McpServerConfig], AbstractAsyncContextManager[ClientSession]]


def _http_timeout(call_timeout: float) -> httpx.Timeout:
    """HTTP_TIMEOUT, with the read timeout raised when a call on this server
    may wait longer than it allows (review round 19). The read timeout ends
    a request that got no bytes for that long; it must never fire before a
    call's own deadline, or a late answer is lost (_McpHttpClient)."""
    read = max(HTTP_TIMEOUT.read or 0.0, call_timeout + HTTP_READ_MARGIN_SECONDS)
    return httpx.Timeout(HTTP_TIMEOUT.connect, read=read,
                         write=HTTP_TIMEOUT.write, pool=HTTP_TIMEOUT.pool)


# Lines with which npm, Node and a terminal surround what a server says.
_NOT_A_REASON = re.compile(
    r"npm (warn|notice)\b|npm error( code \w+| 404)?$|npm error A complete log|at .+[:(]|"
    r"node:|Node\.js v\d|\^+$|throw ", re.I)
_COLORS = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# What brings the programs that most servers are started with.
_BROUGHT_BY = {"npx": "Node.js (https://nodejs.org) brings it",
               "uvx": "uv (https://docs.astral.sh/uv) brings it",
               "docker": "Docker Desktop or OrbStack brings it"}


class _NoProgram(Exception):
    """The server's command is not installed; the text is for the person."""


class _Stderr:
    """A server's stderr. It goes on to ours as before, and its end is kept: a
    server that stops says there why, mostly that a key is missing (Phase 360)."""

    def __init__(self) -> None:
        reads, writes = os.pipe()
        self.file = os.fdopen(writes, "wb", 0)
        self._end = b""
        self._reader = threading.Thread(target=self._read, args=(reads,), daemon=True)
        self._reader.start()

    def _read(self, reads: int) -> None:
        with os.fdopen(reads, "rb", 0) as pipe:
            while block := pipe.read(4096):
                self._end = (self._end + block)[-4000:]
                with contextlib.suppress(Exception):     # a windowed app has none
                    sys.stderr.write(block.decode(errors="replace"))

    def last_words(self) -> str:
        self.file.close()
        self._reader.join(0.3)
        lines = [line.strip() for line in _COLORS.sub(
            "", self._end.decode(errors="replace")).splitlines()]
        return " ".join([line for line in lines
                         if line and not _NOT_A_REASON.match(line)][-4:])[-500:]


@asynccontextmanager
async def default_connector(config: McpServerConfig, *,
                            call_timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
                            http_transport: httpx.AsyncBaseTransport | None = None,
                            ) -> AsyncIterator[ClientSession]:
    """Open the real transport for one server and yield an initialized
    ClientSession. Must be entered and exited by the same task.

    `call_timeout`: the manager's default call timeout, used when the
    server sets no call_timeout_seconds. It sizes the HTTP read timeout so
    every call's own deadline expires first (McpClientManager passes it).

    `http_transport` is for tests only: an in-process httpx transport (such
    as httpx.MockTransport) in place of the network."""
    # Bounds initialize() and list_tools(); call_tool passes its own timeout,
    # which takes precedence in the SDK.
    session_timeout = timedelta(seconds=CONNECT_TIMEOUT_SECONDS)
    if config.transport == "stdio":
        # env = only what the admin configured; the SDK adds its safe default
        # list (HOME, LOGNAME, PATH, SHELL, TERM, USER) and nothing else, so
        # the backend's .env secrets are not inherited by the child. That PATH
        # is a bare one in an app started from Finder: no `npx`, no `uvx`.
        params = StdioServerParameters(
            command=config.command or "",
            args=list(config.args),
            env={"PATH": search_path(os.environ.get("PATH", os.defpath)),
                 **config.env},
            # In that app we run in `/`, and a server that is given "." would
            # offer the whole disk (Phase 359).
            cwd=config.cwd or opens_in(),
        )
        said = _Stderr()
        try:
            async with stdio_client(params, errlog=said.file) as (read, write):
                said.file.close()               # the server has its own
                async with _SafeClientSession(
                        read, write, read_timeout_seconds=session_timeout) as session:
                    await session.initialize()
                    yield session
        except FileNotFoundError as exc:
            if exc.filename != config.command:
                raise                           # its folder
            by = _BROUGHT_BY.get(config.command)
            raise _NoProgram(f"there is no program {config.command!r} on this computer"
                             + (f"; {by}" if by else "")) from None
        except BaseException as exc:
            if words := said.last_words():
                exc.add_note(words)
            raise
        finally:
            said.file.close()
    elif config.transport == "http":
        # A redirect must not carry the configured headers, tokens included,
        # to another server. The SDK sees to it since mcp 1.30: it follows a
        # redirect only within the same scheme, host and port (or from http
        # to https on that host), whatever this client's follow_redirects is.
        timeout = _http_timeout(config.call_timeout_seconds or call_timeout)
        async with _McpHttpClient(headers=dict(config.headers), timeout=timeout,
                                  transport=http_transport) as http_client:
            async with streamable_http_client(config.url or "", http_client=http_client) as (read, write, get_session_id):
                async with _HttpClientSession(read, write, read_timeout_seconds=session_timeout,
                                              get_session_id=get_session_id) as session:
                    await session.initialize()
                    yield session
    else:
        raise ValueError(f"server {config.name} has no usable transport")


async def list_all_tools(session: ClientSession) -> tuple[list[types.Tool], str | None]:
    """Every page of tools/list. Returns (tools, note); note is set when the
    listing had to stop early (the tools gathered so far are still returned)."""
    tools: list[types.Tool] = []
    cursor: str | None = None
    seen: set[str] = set()
    for _ in range(MAX_TOOL_PAGES):
        if cursor is None:
            page = await session.list_tools()
        else:
            page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
        tools.extend(page.tools)
        cursor = page.nextCursor
        if not cursor:
            return tools, None
        if cursor in seen:
            return tools, "the server repeated a pagination cursor; the tool list may be incomplete"
        seen.add(cursor)
    return tools, f"the server returned more than {MAX_TOOL_PAGES} pages of tools; the list was cut there"


# -------------------------------------------------------------- the manager


@dataclass(frozen=True)
class McpListing:
    """What McpClientManager.listing() read from a server, in one listing."""

    offered: list[McpToolSpec]   # the tools offered to the model (build_tool_specs)
    listed_names: list[str]      # every tool name the server listed, offered or not
    skipped: list[dict]          # [{name, reason}]: listed but not offered, and why
    # list_all_tools' note when the listing stopped early (a repeated
    # cursor, too many pages), else None. With a cut listing, "no other
    # tool has this name" and "the server does not list it" cannot be told.
    cut: str | None


class McpServerUnavailable(Exception):
    """tools() could not produce a server's tools. `reason` is safe to show."""

    def __init__(self, server: str, reason: str) -> None:
        super().__init__(f"MCP server {server}: {reason}")
        self.server = server
        self.reason = reason


def _http_404(config: McpServerConfig, exc: McpError) -> bool:
    """The error the HTTP transport makes of an HTTP 404 (HTTP_SESSION_TERMINATED).
    Only the HTTP transport makes it, so from a stdio server the same code
    and message are that server's own answer."""
    return (config.transport == "http"
            and (exc.error.code, exc.error.message) == HTTP_SESSION_TERMINATED)


def _session_ended(config: McpServerConfig, session: ClientSession, exc: McpError) -> bool:
    """The server no longer has this connection's session and did not
    process the request: an HTTP 404 on a connection that holds a session
    id (the MCP spec's rule for a request carrying one). Without a session
    id (a stateless server) a 404 says neither, so it is not this signal
    (review round 17). A session from a connector other than
    default_connector cannot tell, so it never counts."""
    return (_http_404(config, exc) and isinstance(session, _HttpClientSession)
            and session.has_session_id())


class _NotSent(Exception):
    """The request provably never left this process (the connection was
    already gone), so sending it on a new connection cannot run it twice."""


class _ConnectionLost(Exception):
    """The connection ended while a request was waiting for its answer: the
    server may or may not have run it."""


class _Connection:
    """One connection to one server, and the one task that owns it.

    The owner task enters the transport and session context managers, lists
    the tools, then sleeps until told to stop, and exits the contexts itself.
    Calls are made from the callers' own tasks: a ClientSession may be used
    from any task, but its context may only be exited by the task that
    entered it.
    """

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self.session: ClientSession | None = None
        self.tools: list[types.Tool] | None = None
        self.listing_note: str | None = None
        self.error: str | None = None
        # Whether the server answered the last time it was asked: True after
        # its listing or a ping, None when a ping could not tell (no answer
        # in time, or a -32000 error). Read only while `alive`; see
        # McpClientManager._answers.
        self.answered: bool | None = None
        self.ready = asyncio.Event()   # set once listed, or once it failed
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

    @property
    def alive(self) -> bool:
        """The connection has not been closed on our side. NOT proof that
        the server is still there: when a stdio server's process exits, its
        stdout ending does not end the session context, so this stays True
        until something writes to the connection (review round 15)."""
        return self.session is not None and self.task is not None and not self.task.done()


def _leaf_exceptions(exc: BaseException) -> Iterable[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        for inner in exc.exceptions:
            yield from _leaf_exceptions(inner)
    elif not isinstance(exc, asyncio.CancelledError):
        yield exc


_REMOTE = ("start it through mcp-remote, as described at "
           + guide("agent-harness", "External MCP servers"))


def _refused(response: httpx.Response, config: McpServerConfig) -> str:
    """What an HTTP error status means to whoever wrote the config."""
    status = response.status_code
    if status in (401, 403) and config.headers:
        why = f"it did not accept what is under `headers` (HTTP {status})"
    elif status == 401:
        why = (f"it wants a key or a login (HTTP 401): put its key under `headers`, or, "
               f"for a login in the browser, {_REMOTE}")
    elif status == 405:
        why = f"it does not speak Streamable HTTP at this address (HTTP 405): {_REMOTE}"
    else:
        why = f"it answered HTTP {status} {response.reason_phrase}".rstrip()
    try:
        said = " ".join(response.text.split())[:200]
    except httpx.StreamError:                       # it was not read
        said = ""
    return f"{why}. It said: {said}" if said and not said.startswith("<") else why


def _in_words(exc: BaseException, config: McpServerConfig) -> str:
    message = str(exc)
    if isinstance(exc, _NoProgram):
        return message
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.is_error:
        return _refused(exc.response, config)
    if isinstance(exc, httpx.ConnectError):
        return f"nothing answers at its address, or it cannot be reached from here ({message})"
    if isinstance(exc, McpError) and _http_404(config, exc):
        return (f"there is no MCP server at this address (HTTP 404); when it is one that "
                f"ends in /sse, {_REMOTE}")
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _describe(exc: BaseException, config: McpServerConfig) -> str:
    leaves = list(_leaf_exceptions(exc))
    if not leaves:
        return "the connection was cancelled"
    parts = [_in_words(leaf, config) for leaf in leaves[:3]]
    said = " ".join(getattr(exc, "__notes__", []))      # _Stderr.last_words
    return "; ".join(parts)[:400] + (f". It said: {said}" if said else "")


async def _reap(task: asyncio.Task) -> None:
    """Wait for a task we cancelled, and mark its outcome as seen so asyncio
    does not log "exception was never retrieved"."""
    await asyncio.wait({task})
    if not task.cancelled():
        task.exception()


class McpClientManager:
    """All external MCP connections of this backend.

    `configs_loader()` returns the current McpConfig (normally
    `lambda: load_mcp_config(path, os.environ)`). It is read on every use, so
    an edited file applies without a restart: a server whose entry changed
    is reconnected on its next use, and view() closes connections whose
    entry changed, was disabled or was removed.

    `connector(config)` returns an async context manager yielding an
    initialized ClientSession (default: `default_connector`). Tests inject
    in-memory servers here.
    """

    def __init__(
        self,
        configs_loader: Callable[[], McpConfig],
        *,
        connector: Connector | None = None,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
        ping_timeout: float = PING_TIMEOUT_SECONDS,
    ) -> None:
        self._loader = configs_loader
        # The default connector is told the default call timeout, which sizes
        # the HTTP read timeout of a server that sets none (_http_timeout).
        self._connector: Connector = connector or functools.partial(
            default_connector, call_timeout=call_timeout)
        self._call_timeout = call_timeout
        self._connect_timeout = connect_timeout
        self._ping_timeout = ping_timeout
        self._conns: dict[str, _Connection] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._closed = False

    # ---- config

    def config(self) -> McpConfig:
        """The config as it is on disk now."""
        try:
            return self._loader()
        except Exception as exc:  # a broken loader must not take a route down
            logger.warning("MCP config loader failed: %s", type(exc).__name__)
            return McpConfig(path=None, servers=(), config_error=f"the config loader failed: {type(exc).__name__}")

    def server_config(self, name: str) -> McpServerConfig | None:
        """For callers that check a server's flags (operators, auto_approve)."""
        return self.config().get(name)

    def _usable(self, server: str) -> tuple[McpServerConfig | None, str | None]:
        if self._closed:
            return None, "the MCP client has been shut down"
        config = self.config()
        if config.config_error:
            return None, f"the MCP servers config could not be used: {config.config_error}"
        cfg = config.get(server)
        if cfg is None:
            return None, f"no MCP server named {server!r} is configured"
        if not cfg.valid:
            return None, f"MCP server {server} is misconfigured: {cfg.error}"
        if not cfg.enabled:
            return None, f"MCP server {server} is disabled in the config"
        return cfg, None

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())

    # ---- connections

    async def _own(self, conn: _Connection) -> None:
        """The owner task: open, list, wait for stop, close. Never raises
        except CancelledError; failures are recorded on conn.error."""
        try:
            async with self._connector(conn.config) as session:
                tools, note = await list_all_tools(session)
                conn.tools, conn.listing_note = tools, note
                conn.answered = True
                conn.session = session
                conn.ready.set()
                await conn.stop.wait()
        except asyncio.CancelledError:
            if conn.error is None and not conn.stop.is_set():
                conn.error = "the connection was cancelled"
            raise
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # transports raise exception groups
            conn.error = _redact(_describe(exc, conn.config), conn.config)
            logger.warning("MCP server %s: connection ended: %s", conn.config.name, conn.error)
        finally:
            conn.session = None
            conn.ready.set()

    async def _stop(self, conn: _Connection) -> None:
        """Ask the owner task to close the connection and wait for it."""
        task = conn.task
        if task is None or task.done():
            return
        conn.stop.set()
        if conn.session is None:
            # Still connecting: there is no graceful path, and waiting would
            # mean waiting for the connect itself.
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=STOP_GRACE_SECONDS)
        if not done:
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=STOP_GRACE_SECONDS)
            if not done:
                logger.warning("MCP server %s: the connection did not close within %ss",
                               conn.config.name, 2 * STOP_GRACE_SECONDS)

    async def _answers(self, conn: _Connection) -> bool | None:
        """Ask a connection opened earlier whether its server is still there,
        with an MCP ping (review round 15). `alive` cannot tell: a stdio
        server whose process exited leaves it True.

        True: the server answered. Any answer counts: a JSON-RPC error of
        any code but the two below, and an HTTP error status other than
        502/503/504 (_McpHttpClient hands that over as an error answer).
        False: the connection has ended: the ping could not be written, an
        HTTP server said it no longer has the session it gave this
        connection (_session_ended; a 404 without a session id is an
        answer like any other error status), or
        the connection closed on our side (its owner task ended) by the
        time the ping finished, whatever the ping got.
        None: whether it is still there cannot be told. Either no answer
        came within ping_timeout (busy or stuck; a network error, or a
        502/503/504 from a gateway that could not reach the server, is no
        answer either: _McpHttpClient), or the error was
        CONNECTION_CLOSED (-32000): the SDK reports a connection that
        closed while the ping waited with that code, but servers use the
        same code for their own errors, so the two cannot be told apart
        (review round 16). If it did close, the next check's write fails
        (False). The connection is kept either way: closing it would cut
        calls still running on it.

        A ping never ends a connection itself; only the caller closes one,
        and only on False."""
        session, owner = conn.session, conn.task
        if session is None or owner is None or owner.done():
            return False
        answer = await self._ping(session, conn.config)
        if answer is None and not owner.done():
            # "Cannot tell" may be a connection that is closing right now:
            # the SDK answers a waiting ping with -32000 the moment the
            # read side ends, and the owner task ends a few loop steps
            # later. Give it that moment, so a server whose process has
            # exited is reported as ended and not as unknown (review round
            # 26: the answer depended on how many loop steps the ping's own
            # wait happened to take, and a test caught it one run in four).
            # Nothing is cancelled: the owner is only watched.
            await asyncio.wait({owner}, timeout=CLOSING_SETTLE_SECONDS)
        if owner.done():
            return False                 # it closed meanwhile (e.g. its transport failed)
        return answer

    async def _ping(self, session: ClientSession, config: McpServerConfig) -> bool | None:
        """One MCP ping, read as _answers describes (before its owner check)."""
        try:
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow a
            # cancel that arrives just after the call finished (review round 25).
            async with asyncio.timeout(self._ping_timeout):
                await session.send_ping()
        except asyncio.TimeoutError:
            return None
        except (anyio.ClosedResourceError, anyio.BrokenResourceError):
            return False                 # raised by the write: the connection is gone
        except McpError as exc:
            if _session_ended(config, session, exc):
                return False             # the HTTP server no longer has this session
            if exc.error.code in (types.CONNECTION_CLOSED, httpx.codes.REQUEST_TIMEOUT):
                return None              # cannot tell (see above); the session's own read timeout
            return True
        except Exception:
            return None
        return True

    async def _connection(self, cfg: McpServerConfig, *, check: bool = False,
                          connect: bool = True) -> tuple[_Connection | None, str | None, bool]:
        """The live connection for cfg, connecting if there is none.
        Returns (connection or None, why not, whether this connected).

        `check`: a connection opened earlier is first asked whether its
        server is still there (_answers). One that has ended is closed, and
        reconnected when `connect` is True. Callers that trust the listing
        (tools, listing) or report the connection (view) check; call() does
        not, since a send on an ended connection is refused before it
        leaves this process (_NotSent), or answered with the HTTP
        session-ended signal, and then reconnects."""
        async with self._lock(cfg.name):
            if self._closed:
                return None, "the MCP client has been shut down", False
            conn = self._conns.get(cfg.name)
            if conn is not None and conn.alive and _same_connection(conn.config, cfg):
                if not check:
                    return conn, None, False
                conn.answered = await self._answers(conn)
                if conn.answered is not False:
                    return conn, None, False
                # Ended without our side noticing (a stdio server whose
                # process exited, an HTTP server that forgot the session),
                # or its transport failed during the ping (its own error
                # is kept): close it, then reconnect below.
                conn.error = conn.error or "the connection to it had ended"
                if not connect:
                    await self._stop(conn)
                    return None, conn.error, False
            if not connect:
                # Only open connections were to be checked; this one closed
                # (or was replaced) meanwhile. Nothing is started.
                return None, (conn.error if conn is not None else None) or "not connected", False
            if (conn is not None and _same_connection(conn.config, cfg) and conn.task is not None
                    and not conn.task.done() and not conn.ready.is_set()):
                # A connect started by a caller that was interrupted while it
                # waited: finish waiting for it rather than starting another.
                await self._await_ready(conn)
                if conn.alive:
                    return conn, None, False
                return None, conn.error or "the connection ended", False
            if conn is not None:
                # Dead, or opened with an entry that has since changed.
                await self._stop(conn)
                # close() may have run while we waited; a connection opened
                # now would outlive it.
                if self._closed:
                    return None, "the MCP client has been shut down", False
            conn = _Connection(cfg)
            conn.task = asyncio.create_task(self._own(conn), name=f"mcp-server:{cfg.name}")
            self._conns[cfg.name] = conn
            await self._await_ready(conn)
            if conn.alive:
                return conn, None, True
            return None, conn.error or "the connection ended", True

    async def _await_ready(self, conn: _Connection) -> None:
        """Wait for the owner task to finish connecting and listing, or give
        up after connect_timeout and stop it."""
        try:
            async with asyncio.timeout(self._connect_timeout):   # not wait_for: see _ping
                await conn.ready.wait()
        except asyncio.TimeoutError:
            conn.error = f"it did not finish connecting within {self._connect_timeout:g} s"
            if os.path.basename(conn.config.command or "") in _BROUGHT_BY:
                conn.error += ("; the first start downloads the server, and one with a "
                               "login waits for you in the browser: try again after that")
            await self._stop(conn)

    async def _drop_stale(self, config: McpConfig) -> None:
        """Close connections whose entry changed (what the connection is
        made from: _same_connection), was disabled or removed: the next use
        reconnects with the new entry, and a disabled server's process does
        not keep running.

        A file that could not be read closes nothing (review round 26): it
        says nothing about any entry, new calls are refused while it is bad
        (_usable), and a running call is left to finish. Reading it as
        "every entry was removed" cut every running call on every server
        when an admin saved a typo and opened the MCP servers page."""
        if config.config_error:
            return
        for name, conn in list(self._conns.items()):
            cfg = config.get(name)
            if (cfg is not None and _same_connection(cfg, conn.config)
                    and cfg.valid and cfg.enabled):
                continue
            async with self._lock(name):
                if self._conns.get(name) is conn:
                    await self._stop(conn)
                    del self._conns[name]

    # ---- public API

    async def tools(self, server: str) -> list[McpToolSpec]:
        """The server's tools as offered to the model (connects if needed).
        Raises McpServerUnavailable when the server cannot be used."""
        cfg, problem = self._usable(server)
        if cfg is None:
            raise McpServerUnavailable(server, problem or "unavailable")
        conn, error, _ = await self._connection(cfg, check=True)
        if conn is None or conn.tools is None:
            raise McpServerUnavailable(server, f"could not connect: {error}")
        specs, _skipped = build_tool_specs(cfg, conn.tools)
        return specs

    async def listing(self, server: str) -> McpListing:
        """One listing of the server (connects if needed), with everything
        the runtime needs to tell whether a sanitized name stands for
        exactly one of the server's tools: what is offered, every listed
        name, why a listed tool is not offered, and whether the listing was
        cut short. Raises McpServerUnavailable when the server cannot be
        used.

        It is the list read when the connection opened (_own): a live
        connection is never listed again, so a caller must not promise a
        fresh listing while it stays up (review round 14). A connection
        whose server has gone (its process exited) is noticed here and
        reconnected, which reads the list again (review round 15)."""
        cfg, problem = self._usable(server)
        if cfg is None:
            raise McpServerUnavailable(server, problem or "unavailable")
        conn, error, _ = await self._connection(cfg, check=True)
        if conn is None or conn.tools is None:
            raise McpServerUnavailable(server, f"could not connect: {error}")
        tools = list(conn.tools)
        specs, skipped = build_tool_specs(cfg, tools)
        return McpListing(offered=specs, listed_names=[tool.name for tool in tools],
                          skipped=skipped, cut=conn.listing_note)

    async def call(self, server: str, tool: str, args: dict | None, timeout: float | None = None,
                   *, on_dispatch: Callable[[], None] | None = None) -> McpCallResult:
        """Call one tool by the server's own tool name. Never raises for a
        server problem (only CancelledError propagates).

        At most one connection attempt per call: the lazy first connect, or
        one reconnect after a connection that died. A request is re-sent only
        when it provably never left this process, or when the HTTP server
        answered 404 for the session id it gave this connection (per the MCP
        spec it then did not process the request; _session_ended).

        `timeout`: seconds; default the server's call_timeout_seconds, else
        the manager's. A longer `timeout` than that is capped to it.
        `on_dispatch` is called right before the request is handed to the
        connection, so a caller that gets interrupted can tell
        "never sent" from "may have run" (see interrupted_call_text).
        """
        cfg, problem = self._usable(server)
        if cfg is None:
            return McpCallResult(False, f"Error: {problem}", [], "not_configured")
        return await self._call(cfg, tool, args, timeout, on_dispatch, connected_already=False)

    async def _call(self, cfg: McpServerConfig, tool: str, args: dict | None, timeout: float | None,
                    on_dispatch: Callable[[], None] | None, *, connected_already: bool) -> McpCallResult:
        server = cfg.name
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return McpCallResult(False, "Error: MCP tool arguments must be a JSON object", [], "bad_arguments")
        problem = _unsendable(args)
        if problem is not None:
            # Refused here, before anything is dispatched: the request could
            # not be written, so the tool certainly did not run. Left to
            # fail inside the SDK it was reported as "whether the tool ran
            # is unknown" (review round 5).
            return McpCallResult(False, f"Error: the arguments hold {problem}, so the call was not "
                                 f"sent to {server} and {tool} did not run", [], "bad_arguments")
        # A `timeout` argument may shorten the server's call timeout, never
        # lengthen it: the HTTP read timeout is sized from the server's
        # (_http_timeout), so a longer wait could not be honoured.
        seconds = cfg.call_timeout_seconds or self._call_timeout
        if timeout is not None and timeout > 0:
            seconds = min(seconds, timeout)

        connected_this_call = connected_already
        dispatched = False
        while True:
            conn, error, connected = await self._connection_for_call(cfg, may_connect=not connected_this_call)
            connected_this_call = connected_this_call or connected
            if conn is None or conn.session is None or conn.tools is None:
                return McpCallResult(False, _redact(f"Error: server {server} is not connected: {error}", cfg),
                                     [], "not_connected")
            if tool not in {t.name for t in conn.tools}:
                if conn.listing_note is not None:
                    # The listing stopped early, so the tool may be past the
                    # cut: "does not offer" would be a guess (review round 13).
                    return McpCallResult(
                        False,
                        f"Error: {tool!r} was not called: it is not in the part of server {server}'s "
                        f"tool list that could be read ({conn.listing_note}), so whether the server "
                        "still offers it cannot be told",
                        [], "unknown_tool",
                    )
                return McpCallResult(
                    False,
                    f"Error: server {server} does not offer a tool named {tool!r} (it may have been removed "
                    "since this session started)",
                    [], "unknown_tool",
                )
            if on_dispatch is not None and not dispatched:
                on_dispatch()
            dispatched = True
            session = conn.session
            try:
                result = await self._send(conn, session, tool, args, seconds)
            except _NotSent:
                await self._stop(conn)
                if connected_this_call:
                    return McpCallResult(False, f"Error: server {server} is not connected (its connection "
                                         "closed before the request could be sent)", [], "not_connected")
                continue  # one reconnect, then one send
            except _ConnectionLost as lost:
                await self._stop(conn)
                return McpCallResult(
                    False,
                    _redact(f"Error: the connection to {server} ended while {tool} was running ({lost}); "
                            "whether the tool ran is unknown. Check before retrying it.", cfg),
                    [], "connection_lost",
                )
            except McpError as exc:
                if not _session_ended(cfg, session, exc):
                    return self._mcp_error(cfg, tool, seconds, exc)
                # HTTP 404 on this session: the server restarted or let the
                # session expire, and per the MCP spec did not process the
                # request. Like _NotSent: close it, reconnect once, send once
                # more (review round 16).
                await self._stop(conn)
                if connected_this_call:
                    return McpCallResult(
                        False,
                        f"Error: server {server} is not connected: it answered that it does not know "
                        "this connection's session (HTTP 404) even on a new connection. A server answers "
                        f"that way without processing the request, so {tool} did not run.",
                        [], "not_connected",
                    )
                continue  # one reconnect, then one send
            # No RuntimeError branch any more: the SDK's call_tool raised one
            # only from its output-schema check, which _SafeClientSession
            # skips (review round 21). Any other error says nothing about
            # whether the tool ran, so it lands below as outcome unknown.
            except Exception as exc:  # a server problem is a result, not a crash
                logger.warning("MCP call %s/%s failed: %s", server, tool, type(exc).__name__)
                return McpCallResult(
                    False,
                    _redact(f"Error: the call to {server} failed ({type(exc).__name__}: {exc}); "
                            "whether the tool ran is unknown", cfg),
                    [], "internal",
                )
            text, summary = render_call_result(result)
            text = _redact_output(text, cfg)
            if result.isError:
                return McpCallResult(
                    False, "Error: " + (text or f"{server} reported an error for {tool} without details"),
                    summary, "tool_error",
                )
            return McpCallResult(True, text or "(the tool returned no content)", summary, None)

    async def _connection_for_call(
        self, cfg: McpServerConfig, *, may_connect: bool,
    ) -> tuple[_Connection | None, str | None, bool]:
        """Like _connection, but when this call has already used its one
        connection attempt, only an existing live connection will do."""
        if may_connect:
            return await self._connection(cfg)
        conn = self._conns.get(cfg.name)
        if conn is not None and conn.alive and _same_connection(conn.config, cfg):
            return conn, None, False
        return None, (conn.error if conn is not None else None) or "the connection ended", False

    async def _send(self, conn: _Connection, session: ClientSession, tool: str, args: dict,
                    seconds: float) -> types.CallToolResult:
        """call_tool, raced against the owner task: if the connection dies
        while we wait, stop waiting at once instead of until the timeout."""
        owner = conn.task
        if owner is None or owner.done():
            raise _NotSent()
        call = asyncio.create_task(
            session.call_tool(tool, args, read_timeout_seconds=timedelta(seconds=seconds))
        )
        try:
            await asyncio.wait({call, owner}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            call.cancel()
            await _reap(call)
            raise
        if call.done():
            try:
                return call.result()
            except (anyio.ClosedResourceError, anyio.BrokenResourceError) as exc:
                # Raised by the write itself: the message was not delivered.
                raise _NotSent() from exc
        call.cancel()
        await _reap(call)
        raise _ConnectionLost(conn.error or "the connection closed")

    def _mcp_error(self, cfg: McpServerConfig, tool: str, seconds: float,
                   exc: McpError) -> McpCallResult:
        code = exc.error.code
        server = cfg.name
        if code == httpx.codes.REQUEST_TIMEOUT:
            return McpCallResult(
                False,
                f"Error: {server} did not answer {tool} within {seconds:g} s. The request had been sent; "
                "it may still complete there.",
                [], "timeout",
            )
        if _http_404(cfg, exc):
            # An HTTP 404 on a connection with no session id (one with a
            # session id was handled by the caller: _session_ended). A
            # stateless server's 404 says nothing about whether the tool
            # ran, so the outcome is unknown, and the call is not re-sent
            # (review round 17).
            return McpCallResult(
                False,
                _redact(f"Error: the call to {tool} on {server} ended with error code {code} "
                        f"({exc.error.message}), which is how the MCP library reports an HTTP 404 answer. "
                        f"Manifold holds no session id from {server} for this connection, so the 404 does "
                        "not mean the server dropped a session, and whether the tool ran is unknown. "
                        "Check before retrying it.", cfg),
                [], "internal",
            )
        if code == types.CONNECTION_CLOSED:
            # The SDK reports a connection that closed during the call with
            # this code, and servers use the same code for their own errors:
            # the two cannot be told apart. The connection is NOT stopped:
            # if it is a server's answer, stopping would cut the other calls
            # running on it; if it did close, the next send on it is refused
            # before it leaves (_NotSent) and reconnects (review round 16).
            return McpCallResult(
                False,
                _redact(f"Error: the call to {tool} on {server} ended with error code {code} "
                        f"({exc.error.message}). That code means either that the connection closed or that "
                        "the server reported an error of its own, which cannot be told apart, so whether "
                        "the tool ran is unknown. Check before retrying it.", cfg),
                [], "connection_lost",
            )
        return McpCallResult(
            False,
            _redact(f"Error: {server} rejected the call to {tool}: {exc.error.message} (code {code})", cfg),
            [], "protocol",
        )

    async def view(self, refresh: bool = False) -> dict:
        """For GET /harness/mcp-servers. Key names only, never values.

        Every open connection is first asked whether its server is still
        there (a ping, review rounds 15 and 16; see _answers): `connected`
        is True only when it answered (an error answer or an HTTP error
        status counts, except 502/503/504, which a gateway answers when it
        could not reach the server), False when it is not connected (one
        that had ended, such as an HTTP session the server no longer has,
        is closed, with connect_error saying so), and None when that cannot
        be told (no answer within the ping timeout, a 502/503/504, or a
        -32000 error; its connection is kept). A ping never cuts calls running on the connection.

        `refresh=True` also connects every valid, enabled server that is
        not connected (one that had ended included), which lists its tools;
        a server already connected shows the list it gave when it connected
        (it is read once per connection). Otherwise `tools` is None for a
        server not connected (not listed yet, which is not the same as "has
        no tools")."""
        config = self.config()
        await self._drop_stale(config)
        if not self._closed:
            usable = [cfg for cfg in config.servers if cfg.valid and cfg.enabled]
            if not refresh:
                # Without refresh nothing is started: only open connections
                # are checked.
                usable = [cfg for cfg in usable if self._is_open(cfg)]
            await asyncio.gather(*(self._connection(cfg, check=True, connect=refresh)
                                   for cfg in usable))
        servers = []
        for cfg in config.servers:
            entry = cfg.public()
            entry["call_timeout_seconds"] = cfg.call_timeout_seconds or self._call_timeout
            conn = self._conns.get(cfg.name)
            if conn is not None and not _same_connection(conn.config, cfg):
                conn = None
            live = conn is not None and conn.alive
            entry["connected"] = conn.answered if live and conn is not None else False
            entry["connect_error"] = conn.error if conn is not None and not live else None
            if live and conn is not None and conn.tools is not None:
                specs, skipped = build_tool_specs(cfg, conn.tools)
                entry["tools"] = [spec.view() for spec in specs]
                entry["tools_tokens"] = sum(map(_tokens_of, specs))
                entry["skipped_tools"] = skipped
                entry["listing_note"] = conn.listing_note
            else:
                entry["tools"] = entry["tools_tokens"] = None
                entry["skipped_tools"] = None
                entry["listing_note"] = None
            servers.append(entry)
        return {"config_path": config.path, "config_error": config.config_error, "servers": servers}

    def _is_open(self, cfg: McpServerConfig) -> bool:
        conn = self._conns.get(cfg.name)
        return conn is not None and conn.alive and _same_connection(conn.config, cfg)

    async def close(self) -> None:
        """Close every connection, each in its owner task. After this, every
        call answers "shut down" and nothing reconnects."""
        self._closed = True
        conns = list(self._conns.values())
        self._conns.clear()
        await asyncio.gather(*(self._stop(conn) for conn in conns))
