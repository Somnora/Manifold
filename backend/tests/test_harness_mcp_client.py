"""Phase 119: the harness MCP client (app/harness/mcp_client.py).

Everything runs in this process. The fake MCP servers are FastMCP and
low-level `Server` objects connected through `mcp.shared.memory`, wrapped as
connectors. No subprocess, no network, no real config file outside tmp_path.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import os
import time
from contextlib import asynccontextmanager

import anyio
import httpx
import pytest
from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_connected_server_and_client_session

from app.config import search_path
from app.harness import mcp_client as mc
from app.harness.mcp_client import (
    McpClientManager,
    McpServerUnavailable,
    auto_approve_keys,
    build_tool_specs,
    interrupted_call_text,
    load_mcp_config,
    mcp_config_path,
    namespaced_tool_name,
    parse_namespaced,
    sanitize_tool_name,
)

# --------------------------------------------------------------- fakes


def make_fake_server() -> FastMCP:
    """Three tools; read_thing carries readOnlyHint (reported, never trusted)."""
    srv = FastMCP("fake")

    @srv.tool(annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def read_thing(path: str) -> str:
        """Read a thing."""
        return f"read {path}"

    @srv.tool()
    def boom() -> str:
        """Always fails."""
        raise ValueError("kaboom")

    @srv.tool()
    async def slow(seconds: float = 5.0) -> str:
        """Sleeps, then answers."""
        await anyio.sleep(seconds)
        return "late"

    return srv


def make_paged_server(names: list[str], *, page_size: int = 2, seen: list | None = None,
                      loop_cursor: bool = False) -> Server:
    """A low-level server that paginates tools/list. The handler is typed
    exactly ListToolsRequest (no default) so the SDK passes the request, and
    it accepts None because the SDK's call-time cache refresh passes None."""
    low = Server("paged")
    tools = [types.Tool(name=n, description=f"tool {n}", inputSchema={"type": "object", "properties": {}})
             for n in names]

    @low.list_tools()
    async def list_tools(req: types.ListToolsRequest) -> types.ListToolsResult:
        cursor = req.params.cursor if req is not None and req.params is not None else None
        if seen is not None and req is not None:
            seen.append(cursor)
        if loop_cursor:
            return types.ListToolsResult(tools=tools[:1], nextCursor="again")
        start = int(cursor or 0)
        end = start + page_size
        return types.ListToolsResult(tools=tools[start:end], nextCursor=str(end) if end < len(tools) else None)

    @low.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        return [types.TextContent(type="text", text=f"called {name} {json.dumps(arguments, sort_keys=True)}")]

    return low


PNG_BYTES = b"\x89PNG\r\n"


def make_content_server() -> Server:
    """Returns every content block type, an empty result and a bare error."""
    low = Server("content")
    schema = {"type": "object", "properties": {}}

    @low.list_tools()
    async def list_tools(req: types.ListToolsRequest) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name="mixed", inputSchema=schema),
            types.Tool(name="empty", inputSchema=schema),
            types.Tool(name="bare_error", inputSchema=schema),
            types.Tool(name="structured_only", inputSchema=schema),
        ])

    @low.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        if name == "mixed":
            return types.CallToolResult(content=[
                types.TextContent(type="text", text="hello"),
                types.ImageContent(type="image", data=base64.b64encode(PNG_BYTES).decode(), mimeType="image/png"),
                types.AudioContent(type="audio", data="not base64 !!", mimeType="audio/wav"),
                types.EmbeddedResource(type="resource", resource=types.TextResourceContents(
                    uri="file:///notes.txt", mimeType="text/plain", text="note body")),
                types.EmbeddedResource(type="resource", resource=types.BlobResourceContents(
                    uri="file:///blob.bin", blob=base64.b64encode(b"12345").decode())),
                types.ResourceLink(type="resource_link", uri="https://example.com/doc", name="doc"),
            ])
        if name == "empty":
            return types.CallToolResult(content=[])
        if name == "structured_only":
            return types.CallToolResult(content=[], structuredContent={"b": 2, "a": 1})
        return types.CallToolResult(content=[], isError=True)

    return low


async def _fail_when_set(event: asyncio.Event) -> None:
    await event.wait()
    raise ConnectionResetError("the test dropped the connection")


class FakeConnectors:
    """A connector over in-memory servers. Counts connections per server,
    can refuse to connect, and can drop a live connection on demand (the
    transport's task group then fails, as a real transport's does when its
    process or socket dies)."""

    def __init__(self, factories: dict) -> None:
        self.factories = factories
        self.opens: collections.Counter = collections.Counter()
        self.refuse: dict[str, str] = {}
        self.configs: list = []
        self._drops: dict[str, asyncio.Event] = {}

    def drop(self, name: str) -> None:
        self._drops[name].set()

    @asynccontextmanager
    async def __call__(self, config):
        self.opens[config.name] += 1
        self.configs.append(config)
        if config.name in self.refuse:
            raise ConnectionRefusedError(self.refuse[config.name])
        drop = asyncio.Event()
        self._drops[config.name] = drop
        async with create_connected_server_and_client_session(self.factories[config.name]()) as session:
            async with anyio.create_task_group() as tg:
                tg.start_soon(_fail_when_set, drop)
                yield session
                tg.cancel_scope.cancel()


def loader_for(servers: dict, environ: dict | None = None):
    text = json.dumps({"mcpServers": servers})
    return lambda: load_mcp_config(text, environ or {})


def make_manager(servers: dict, factories: dict, environ: dict | None = None, **kwargs):
    connectors = FakeConnectors(factories)
    manager = McpClientManager(loader_for(servers, environ), connector=connectors, **kwargs)
    return manager, connectors


def other_tasks() -> list[asyncio.Task]:
    me = asyncio.current_task()
    return [t for t in asyncio.all_tasks() if t is not me and not t.done()]


def parse(servers: dict, environ: dict | None = None):
    return load_mcp_config(json.dumps({"mcpServers": servers}), environ or {})


# ------------------------------------------------------- config parsing


def test_valid_stdio_and_http_entries_parse():
    config = parse({
        "gh": {"command": "npx", "args": ["-y", "server-github"], "env": {"TOKEN": "${GH}"},
               "auto_approve": ["search"], "call_timeout_seconds": 12},
        "docs": {"url": "https://docs.example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS}"}},
    }, {"GH": "gh-value-0001", "DOCS": "docs-value-0002"})
    assert config.config_error is None
    gh, docs = config.servers
    assert (gh.valid, gh.error, gh.transport, gh.enabled, gh.operators) == (True, None, "stdio", True, False)
    assert gh.command == "npx" and gh.args == ("-y", "server-github")
    assert gh.env == {"TOKEN": "gh-value-0001"} and gh.env_keys == ("TOKEN",)
    assert gh.auto_approve == ("search",) and gh.call_timeout_seconds == 12.0
    assert (docs.valid, docs.transport, docs.command) == (True, "http", None)
    assert docs.headers == {"Authorization": "Bearer docs-value-0002"}
    assert docs.header_keys == ("Authorization",) and docs.url_origin == "https://docs.example.com"
    assert config.get("docs") is docs and config.get("nope") is None


@pytest.mark.parametrize("name", [
    "has_underscore", "Upper", "-leading-dash", "a" * 33, "", "dot.name", "space name", "ünïcode",
])
def test_bad_server_names_are_invalid(name):
    server = parse({name: {"command": "x"}}).servers[0]
    assert server.valid is False
    assert "invalid server name" in server.error
    assert "no '_'" in server.error


@pytest.mark.parametrize("name", ["a", "0", "github", "my-server-2", "a" * 32])
def test_good_server_names_are_valid(name):
    assert parse({name: {"command": "x"}}).servers[0].valid is True


def test_both_command_and_url_refused():
    server = parse({"s": {"command": "x", "url": "https://h/mcp"}}).servers[0]
    assert server.valid is False and "exactly one of command" in server.error and "not both" in server.error
    assert server.transport is None


def test_neither_command_nor_url_refused():
    server = parse({"s": {"args": []}}).servers[0]
    assert server.valid is False and "exactly one of command" in server.error


@pytest.mark.parametrize("url", ["http://example.com/mcp", "http://10.0.0.5:8080/mcp", "http://localhost.evil.com/mcp"])
def test_plain_http_to_a_remote_host_refused(url):
    server = parse({"s": {"url": url}}).servers[0]
    assert server.valid is False and "plain http is only allowed to localhost" in server.error


@pytest.mark.parametrize("url", ["http://localhost:3000/mcp", "http://127.0.0.1/mcp", "http://[::1]:9000/mcp",
                                 "https://anything.example.com/mcp"])
def test_localhost_http_and_any_https_allowed(url):
    assert parse({"s": {"url": url}}).servers[0].valid is True


@pytest.mark.parametrize("url,expected", [
    ("ftp://example.com/x", "must start with https://"),
    ("https://user:pw-secret-value@example.com/mcp", "must not carry credentials"),
    ("https:///nohost", "no host"),
    ("https://example.com:notaport/x", "not a valid URL"),
])
def test_bad_urls_refused(url, expected):
    server = parse({"s": {"url": url}}).servers[0]
    assert server.valid is False and expected in server.error
    assert "pw-secret-value" not in server.error


def test_missing_env_var_is_named_without_any_value():
    environ = {"PRESENT": "present-secret-value-123", "OTHER": "other-secret-value-456"}
    server = parse({"s": {"command": "x", "env": {"A": "${PRESENT}", "B": "${ABSENT_VAR}",
                                                   "C": "literal-value-789"}}}, environ).servers[0]
    assert server.valid is False
    assert "missing env var ABSENT_VAR" in server.error
    for value in [*environ.values(), "literal-value-789"]:
        assert value not in server.error
        assert value not in repr(server)
    # An invalid entry carries no resolved values at all.
    assert server.env == {}


def test_empty_and_malformed_placeholders_refused():
    server = parse({"s": {"url": "https://h/mcp", "headers": {
        "X-A": "${EMPTY}", "X-B": "${1BAD}", "X-C": "Bearer ${UNCLOSED"}}}, {"EMPTY": ""}).servers[0]
    assert server.valid is False
    assert "env var EMPTY is empty" in server.error
    assert "malformed placeholder in headers X-B" in server.error
    assert "headers X-C" in server.error


def test_placeholders_are_only_resolved_in_env_and_headers():
    server = parse({"s": {"command": "run-${TOOL}", "args": ["--token", "${TOKEN}"]}},
                   {"TOOL": "x", "TOKEN": "t"}).servers[0]
    assert server.valid is False
    assert "found one in command" in server.error and "found one in args" in server.error


def test_invalid_json_sets_config_error_and_never_raises():
    config = load_mcp_config('{"mcpServers": {"s": {"command": "x",}}}', {})
    assert config.servers == ()
    assert config.config_error.startswith("invalid JSON:")
    assert "line 1" in config.config_error


def test_invalid_json_in_a_file_sets_config_error(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text('{"mcpServers": {"s": {"headers": {"A": "literal-secret-abc"}} ')
    config = load_mcp_config(path, {})
    assert config.path == str(path) and config.servers == ()
    assert config.config_error.startswith("invalid JSON:")
    assert "literal-secret-abc" not in config.config_error


def test_missing_file_means_no_servers(tmp_path):
    config = load_mcp_config(tmp_path / "absent.json", {})
    assert (config.servers, config.config_error) == ((), None)
    # A str that does not look like JSON text is a path too.
    assert load_mcp_config(str(tmp_path / "absent.json"), {}).config_error is None


def test_a_directory_or_non_utf8_file_is_a_config_error(tmp_path):
    assert "could not read the file" in load_mcp_config(tmp_path, {}).config_error
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"mcpServers": {"\xff": {}}}')
    assert load_mcp_config(bad, {}).config_error == "the file is not UTF-8 text"


def test_file_is_read_from_a_path(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"mcpServers": {"fs": {"command": "x"}}}))
    config = load_mcp_config(path, {})
    assert config.config_error is None and [s.name for s in config.servers] == ["fs"]


@pytest.mark.parametrize("text,expected", [
    ("[]", "top level must be a JSON object"),
    ("{}", 'no "mcpServers" object'),
    ('{"mcpServers": []}', 'no "mcpServers" object'),
])
def test_wrong_top_level_shape_is_a_config_error(text, expected):
    config = load_mcp_config(text, {})
    assert config.servers == () and expected in config.config_error


@pytest.mark.parametrize("entry,expected", [
    ("not an object", "must be a JSON object"),
    ({"command": ""}, "command must be a non-empty string"),
    ({"command": "x", "args": "-y"}, "args must be a list of strings"),
    ({"command": "x", "args": [1]}, "args must be a list of strings"),
    ({"command": "x", "env": ["A"]}, "env must be an object"),
    ({"command": "x", "env": {"A": 1}}, "env A: the value must be a string"),
    ({"command": "x", "env": {"BAD-KEY": "v"}}, "env has an invalid name"),
    ({"url": "https://h/mcp", "headers": {"Bad Header": "v"}}, "headers has an invalid name"),
    ({"command": "x", "auto_approve": "tool"}, "auto_approve must be a list"),
    ({"command": "x", "enabled": "yes"}, "enabled must be true or false"),
    ({"command": "x", "call_timeout_seconds": 0}, "call_timeout_seconds must be"),
    ({"command": "x", "call_timeout_seconds": True}, "call_timeout_seconds must be"),
    ({"command": "x", "call_timeout_seconds": 99999}, "call_timeout_seconds must be"),
    ({"command": "x", "cwd": "relative/dir"}, "cwd must be an absolute path"),
    ({"command": "x", "headers": {"A": "v"}}, "headers only apply to an http server"),
    ({"url": "https://h/mcp", "env": {"A": "v"}}, "env only applies to a stdio server"),
    ({"url": "https://h/mcp", "args": ["x"]}, "args only apply to a stdio server"),
    ({"command": "x", "autoApprove": ["t"], "enable": False}, "unknown field(s): autoApprove, enable"),
    ({"command": "x", "type": "sse"}, "unsupported type 'sse'"),
    ({"command": "x", "type": "http"}, 'type "http" needs url'),
    ({"url": "https://h/mcp", "type": "stdio"}, 'type "stdio" needs command'),
])
def test_entry_problems_are_reported(entry, expected):
    server = parse({"s": entry}).servers[0]
    assert server.valid is False
    assert expected in server.error


@pytest.mark.parametrize("entry", [
    {"url": "https://[::1"}, {"url": "http://[zz"}, {"url": 123}, {"url": ""}, {"command": ["x"]},
    {"command": "x", "env": {"A": None}}, {"command": "x", "env": "A=1"}, {"url": "https://h/m", "headers": []},
    {"command": "x", "type": 5}, {"command": "x", "type": ["stdio"]}, {"command": "x", "cwd": 5},
    {"command": "x", "args": None, "auto_approve": None}, {"command": "x", "auto_approve": [""]},
    {"command": "x", "call_timeout_seconds": "5"}, {"command": "x", "env": {"A": "${}"}},
    {"command": "x", "env": {"A": "$${X}}"}}, {"command": None, "url": None}, None, 7, [],
])
def test_hostile_entries_never_raise(entry):
    server = parse({"s": entry}).servers[0]
    assert server.name == "s"
    assert isinstance(server.valid, bool)
    json.dumps(server.public())


def test_non_finite_numbers_are_refused():
    config = load_mcp_config('{"mcpServers": {"s": {"command": "x", "call_timeout_seconds": NaN},'
                             ' "t": {"command": "x", "call_timeout_seconds": Infinity}}}', {})
    assert [s.valid for s in config.servers] == [False, False]


def test_one_bad_entry_does_not_hide_the_others():
    config = parse({"good": {"command": "x"}, "bad_name": {"command": "x"}})
    assert [(s.name, s.valid) for s in config.servers] == [("good", True), ("bad_name", False)]


def test_a_server_defined_twice_is_reported():
    config = load_mcp_config('{"mcpServers": {"s": {"command": "a"}, "s": {"command": "b"}}}', {})
    assert len(config.servers) == 1
    assert config.servers[0].valid is False and "defined more than once" in config.servers[0].error


def test_type_field_accepted_when_consistent():
    config = parse({"a": {"type": "stdio", "command": "x"}, "b": {"type": "http", "url": "https://h/m"},
                    "c": {"type": "streamable-http", "url": "https://h/m"}})
    assert all(s.valid for s in config.servers)


def test_operators_flag_defaults_false_and_must_be_a_literal_true():
    config = parse({
        "plain": {"command": "x"},
        "shared": {"command": "x", "operators": True},
        "explicit-no": {"command": "x", "operators": False},
        "stringly": {"command": "x", "operators": "true"},
    })
    flags = {s.name: (s.valid, s.operators) for s in config.servers}
    assert flags == {"plain": (True, False), "shared": (True, True), "explicit-no": (True, False),
                     "stringly": (False, False)}
    assert "operators must be true or false" in config.get("stringly").error
    assert config.get("shared").public()["operators"] is True


def test_enabled_flag_parses():
    config = parse({"on": {"command": "x"}, "off": {"command": "x", "enabled": False}})
    assert (config.get("on").enabled, config.get("off").enabled) == (True, False)
    assert config.get("off").valid is True


def test_config_repr_and_public_view_carry_no_values():
    environ = {"TOK": "environ-secret-value-1"}
    server = parse({"s": {"command": "x", "args": ["--key", "arg-literal-secret-2"],
                          "env": {"A": "${TOK}", "B": "env-literal-secret-3"}}}, environ).servers[0]
    assert server.valid
    text = repr(server) + json.dumps(server.public())
    for value in ("environ-secret-value-1", "arg-literal-secret-2", "env-literal-secret-3"):
        assert value not in text
    assert server.public()["env_keys"] == ["A", "B"]


def test_mcp_config_path_resolves_against_the_db_directory(tmp_path):
    db_path = str(tmp_path / "data" / "manifold.db")
    assert mcp_config_path(db_path, "mcp_servers.json") == tmp_path / "data" / "mcp_servers.json"
    assert mcp_config_path(db_path, str(tmp_path / "elsewhere.json")) == tmp_path / "elsewhere.json"


# --------------------------------------------------- names and specs (pure)


def _tool(name: str, **kwargs) -> types.Tool:
    kwargs.setdefault("inputSchema", {"type": "object", "properties": {}})
    return types.Tool(name=name, **kwargs)


def _cfg(name: str = "srv", **entry):
    entry.setdefault("command", "x")
    return parse({name: entry}).servers[0]


def test_sanitize_and_namespace():
    assert sanitize_tool_name("read.file") == "read_file"
    assert sanitize_tool_name("weird name!/x") == "weird_name__x"
    assert sanitize_tool_name("ok-name_1") == "ok-name_1"
    assert namespaced_tool_name("gh", "search.code") == "mcp__gh__search_code"


def test_parse_namespaced_is_unambiguous():
    assert parse_namespaced("mcp__gh__search_code") == ("gh", "search_code")
    assert parse_namespaced("mcp__gh__a__b") == ("gh", "a__b")
    assert parse_namespaced("mcp__my-srv__t") == ("my-srv", "t")
    for bad in ("read_file", "mcp__gh", "mcp__gh__", "mcp__Bad__t", "mcp____t"):
        assert parse_namespaced(bad) is None


def test_names_over_64_characters_are_skipped_with_a_reason():
    cfg = _cfg("s")  # "mcp__s__" is 8 characters
    fits, too_long = "a" * 56, "b" * 57
    specs, skipped = build_tool_specs(cfg, [_tool(fits), _tool(too_long)])
    assert [s.namespaced for s in specs] == [f"mcp__s__{fits}"]
    assert len(specs[0].namespaced) == 64
    assert skipped == [{"name": too_long, "reason": f"mcp__s__{too_long} is 65 characters; the limit is 64"}]


def test_collisions_keep_the_clean_name_or_skip_all():
    cfg = _cfg("s")
    specs, skipped = build_tool_specs(cfg, [
        _tool("a.b"), _tool("a_b"),          # a_b is already clean: it wins
        _tool("x.y"), _tool("x y"),          # neither is clean: both skipped
        _tool("dup"), _tool("dup"),          # listed twice by the server: kept once
        _tool("p.q"), _tool("p.q"),          # same, for a name that needs sanitizing
    ])
    assert [(s.name, s.namespaced) for s in specs] == [
        ("a_b", "mcp__s__a_b"), ("dup", "mcp__s__dup"), ("p.q", "mcp__s__p_q"),
    ]
    reasons = {(item["name"], item["reason"]) for item in skipped}
    assert ("a.b", "its name mcp__s__a_b collides with 'a_b'") in reasons
    assert ("x.y", "its name mcp__s__x_y collides with 'x y'") in reasons
    assert ("x y", "its name mcp__s__x_y collides with 'x.y'") in reasons
    assert ("dup", "the server listed this tool more than once") in reasons
    assert ("p.q", "the server listed this tool more than once") in reasons
    assert len(skipped) == 5


def test_description_cap_schema_default_hints_and_auto_approve():
    cfg = _cfg("s", auto_approve=["safe"])
    specs, skipped = build_tool_specs(cfg, [
        _tool("safe", description="d" * 2000, inputSchema={},
              annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False)),
        _tool("plain"),
        _tool("no_type", inputSchema={"properties": {"q": {"type": "string"}}}),
        _tool("array_schema", inputSchema={"type": "array"}),
    ])
    assert skipped == [{"name": "array_schema", "reason": "its input schema is type 'array', not an object"}]
    by_name = {s.name: s for s in specs}
    safe = by_name["safe"]
    assert len(safe.description) == 1024 and safe.description.endswith("...")
    assert safe.input_schema == {"type": "object", "properties": {}}
    # Hints exactly as reported; a hint the server did not send is absent, not defaulted.
    assert safe.hints == {"readOnlyHint": True, "destructiveHint": False}
    assert by_name["plain"].hints == {} and by_name["plain"].description == ""
    assert by_name["no_type"].input_schema == {"type": "object", "properties": {"q": {"type": "string"}}}
    assert (safe.auto_approved, by_name["plain"].auto_approved) == (True, False)
    assert auto_approve_keys(specs) == {"s__safe"}


def test_auto_approve_matches_the_servers_own_name_exactly():
    cfg = _cfg("s", auto_approve=["read_file"])  # the sanitized form of "read.file"
    specs, _ = build_tool_specs(cfg, [_tool("read.file")])
    assert specs[0].auto_approved is False


# ------------------------------------------------------------ the manager


async def test_discovery_namespacing_and_hints():
    manager, connectors = make_manager({"fake": {"command": "x", "auto_approve": ["read_thing"]}},
                                       {"fake": make_fake_server})
    try:
        specs = await manager.tools("fake")
        assert [s.namespaced for s in specs] == ["mcp__fake__boom", "mcp__fake__read_thing", "mcp__fake__slow"]
        read = next(s for s in specs if s.name == "read_thing")
        assert read.description == "Read a thing."
        assert read.hints == {"readOnlyHint": True, "openWorldHint": False}
        assert read.auto_approved is True
        assert read.input_schema["type"] == "object" and "path" in read.input_schema["properties"]
        assert auto_approve_keys(specs) == {"fake__read_thing"}
        # A second listing reuses the connection.
        await manager.tools("fake")
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()


async def test_pagination_lists_every_page():
    seen: list = []
    names = [f"t{i}" for i in range(5)]
    manager, _ = make_manager({"paged": {"command": "x"}},
                              {"paged": lambda: make_paged_server(names, page_size=2, seen=seen)})
    try:
        specs = await manager.tools("paged")
        assert [s.name for s in specs] == names
        assert seen == [None, "2", "4"]
        # The last page's tool is callable (the server's cache refresh passes None).
        result = await manager.call("paged", "t4", {"k": 1})
        assert (result.ok, result.text) == (True, 'called t4 {"k": 1}')
        view = await manager.view()
        assert view["servers"][0]["listing_note"] is None
    finally:
        await manager.close()


async def test_pagination_stops_on_a_repeated_cursor():
    manager, _ = make_manager({"loop": {"command": "x"}},
                              {"loop": lambda: make_paged_server(["only"], loop_cursor=True)})
    try:
        await manager.tools("loop")
        view = await manager.view()
        assert "repeated a pagination cursor" in view["servers"][0]["listing_note"]
    finally:
        await manager.close()


async def test_call_ok_and_tool_errors():
    manager, _ = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        ok = await manager.call("fake", "read_thing", {"path": "a.txt"})
        assert (ok.ok, ok.text, ok.error_kind) == (True, "read a.txt", None)
        assert ok.content_summary == [{"type": "text", "chars": len("read a.txt")}]

        raised = await manager.call("fake", "boom", {})
        assert raised.ok is False and raised.error_kind == "tool_error"
        assert raised.text.startswith("Error: ") and "kaboom" in raised.text

        bad_args = await manager.call("fake", "read_thing", {})
        assert bad_args.ok is False and bad_args.error_kind == "tool_error"

        not_object = await manager.call("fake", "read_thing", ["a"])
        assert (not_object.ok, not_object.error_kind) == (False, "bad_arguments")
    finally:
        await manager.close()


async def test_calling_a_tool_the_server_does_not_offer_sends_nothing():
    calls: list[str] = []
    srv = FastMCP("spy")

    @srv.tool()
    def present() -> str:
        calls.append("present")
        return "here"

    manager, _ = make_manager({"spy": {"command": "x"}}, {"spy": lambda: srv})
    try:
        result = await manager.call("spy", "gone", {})
        assert (result.ok, result.error_kind) == (False, "unknown_tool")
        assert "does not offer a tool named 'gone'" in result.text
        assert calls == []
    finally:
        await manager.close()


async def test_a_tool_slower_than_the_timeout_times_out():
    manager, _ = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        started = time.monotonic()
        result = await manager.call("fake", "slow", {"seconds": 5}, timeout=0.2)
        assert time.monotonic() - started < 3
        assert (result.ok, result.error_kind) == (False, "timeout")
        assert result.text == ("Error: fake did not answer slow within 0.2 s. The request had been sent; "
                               "it may still complete there.")
        # The connection survives a timeout.
        assert (await manager.call("fake", "read_thing", {"path": "x"})).ok is True
    finally:
        await manager.close()


async def test_per_server_call_timeout_applies():
    manager, _ = make_manager({"fake": {"command": "x", "call_timeout_seconds": 0.2}}, {"fake": make_fake_server},
                              call_timeout=60)
    try:
        result = await manager.call("fake", "slow", {"seconds": 5})
        assert result.error_kind == "timeout" and "within 0.2 s" in result.text
    finally:
        await manager.close()


async def test_content_summaries_for_binary_and_resource_blocks():
    manager, _ = make_manager({"content": {"command": "x"}}, {"content": make_content_server})
    try:
        mixed = await manager.call("content", "mixed", {})
        assert mixed.ok is True
        assert mixed.text.split("\n") == [
            "hello",
            f"[image: image/png, {len(PNG_BYTES)} bytes]",
            "[audio: audio/wav, size unknown]",
            "[resource: file:///notes.txt]",
            "note body",
            "[resource: file:///blob.bin, unknown type, 5 bytes]",
            "[resource: https://example.com/doc]",
        ]
        assert mixed.content_summary == [
            {"type": "text", "chars": 5},
            {"type": "image", "mime_type": "image/png", "bytes": len(PNG_BYTES)},
            {"type": "audio", "mime_type": "audio/wav", "bytes": None},
            {"type": "resource", "uri": "file:///notes.txt", "mime_type": "text/plain", "chars": 9},
            {"type": "resource", "uri": "file:///blob.bin", "mime_type": None, "bytes": 5},
            {"type": "resource_link", "uri": "https://example.com/doc", "name": "doc"},
        ]
        # The image bytes never reach the text.
        assert base64.b64encode(PNG_BYTES).decode() not in mixed.text

        empty = await manager.call("content", "empty", {})
        assert (empty.ok, empty.text, empty.content_summary) == (True, "(the tool returned no content)", [])

        structured = await manager.call("content", "structured_only", {})
        assert (structured.ok, structured.text) == (True, '{"a": 1, "b": 2}')

        bare = await manager.call("content", "bare_error", {})
        assert (bare.ok, bare.text) == (False, "Error: content reported an error for bare_error without details")
    finally:
        await manager.close()


async def test_view_lists_tools_only_after_refresh_and_never_shows_values():
    environ = {"GH_TOKEN": "ghp-environ-secret-value", "DOCS_TOKEN": "docs-environ-secret-value"}
    servers = {
        "gh": {"command": "npx", "args": ["-y", "server-github", "arg-literal-secret"],
               "env": {"GITHUB_TOKEN": "${GH_TOKEN}", "LITERAL": "env-literal-secret-value"},
               "operators": True, "auto_approve": ["read_thing"]},
        "docs": {"url": "https://docs.example.com/mcp?key=query-secret-value",
                 "headers": {"Authorization": "Bearer ${DOCS_TOKEN}", "X-Literal": "header-literal-secret"}},
        "off": {"command": "x", "enabled": False},
        "Broken_Name": {"command": "x"},
    }
    manager, connectors = make_manager(servers, {"gh": make_fake_server, "docs": make_fake_server}, environ)
    try:
        before = await manager.view()
        assert before["config_error"] is None and before["config_path"] is None
        by_name = {s["name"]: s for s in before["servers"]}
        assert by_name["gh"]["tools"] is None and by_name["gh"]["connected"] is False
        assert sum(connectors.opens.values()) == 0  # view(refresh=False) connects nothing

        after = await manager.view(refresh=True)
        by_name = {s["name"]: s for s in after["servers"]}
        gh, docs = by_name["gh"], by_name["docs"]
        assert gh["connected"] is True and gh["operators"] is True and docs["operators"] is False
        assert gh["transport"] == "stdio" and docs["transport"] == "http"
        assert gh["env_keys"] == ["GITHUB_TOKEN", "LITERAL"] and gh["header_keys"] == []
        assert docs["header_keys"] == ["Authorization", "X-Literal"]
        assert docs["url_origin"] == "https://docs.example.com"
        assert {t["name"]: t["auto_approved"] for t in gh["tools"]} == {
            "boom": False, "read_thing": True, "slow": False}
        read = next(t for t in gh["tools"] if t["name"] == "read_thing")
        assert read == {"name": "read_thing", "namespaced": "mcp__gh__read_thing",
                        "description": "Read a thing.",
                        "hints": {"readOnlyHint": True, "openWorldHint": False}, "auto_approved": True}
        assert gh["skipped_tools"] == []
        # Disabled and invalid servers are shown but never connected.
        assert by_name["off"]["connected"] is False and by_name["off"]["tools"] is None
        assert by_name["Broken_Name"]["valid"] is False
        assert connectors.opens == {"gh": 1, "docs": 1}

        dumped = json.dumps([before, after])
        for value in (*environ.values(), "env-literal-secret-value", "header-literal-secret",
                      "query-secret-value", "arg-literal-secret"):
            assert value not in dumped
        # The connector still received the resolved values.
        sent = {c.name: c for c in connectors.configs}
        assert sent["gh"].env["GITHUB_TOKEN"] == "ghp-environ-secret-value"
        assert sent["docs"].headers["Authorization"] == "Bearer docs-environ-secret-value"
    finally:
        await manager.close()


async def test_connect_errors_are_shown_without_values():
    environ = {"TOKEN": "tok-environ-secret-value"}
    manager, connectors = make_manager({"gh": {"command": "x", "env": {"T": "${TOKEN}"}}},
                                       {"gh": make_fake_server}, environ)
    connectors.refuse["gh"] = "auth failed for token tok-environ-secret-value"
    try:
        view = await manager.view(refresh=True)
        entry = view["servers"][0]
        assert entry["connected"] is False and entry["tools"] is None
        assert "ConnectionRefusedError" in entry["connect_error"]
        assert "[redacted]" in entry["connect_error"]
        assert "tok-environ-secret-value" not in json.dumps(view)
        with pytest.raises(McpServerUnavailable) as raised:
            await manager.tools("gh")
        assert "tok-environ-secret-value" not in str(raised.value)
    finally:
        await manager.close()


async def test_config_problems_are_reported_by_view_and_calls(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text("{not json")
    manager = McpClientManager(lambda: load_mcp_config(path, {}), connector=FakeConnectors({}))
    try:
        view = await manager.view(refresh=True)
        assert view["config_path"] == str(path) and view["config_error"].startswith("invalid JSON")
        assert view["servers"] == []
        result = await manager.call("any", "tool", {})
        assert (result.ok, result.error_kind) == (False, "not_configured")
        assert "could not be used: invalid JSON" in result.text
    finally:
        await manager.close()


async def test_disabled_misconfigured_and_unknown_servers_never_connect():
    manager, connectors = make_manager(
        {"off": {"command": "x", "enabled": False}, "bad": {"command": "x", "url": "https://h/m"}},
        {"off": make_fake_server, "bad": make_fake_server})
    try:
        for server, expected in (("off", "disabled in the config"), ("bad", "misconfigured"),
                                 ("nope", "no MCP server named 'nope'")):
            result = await manager.call(server, "read_thing", {})
            assert (result.ok, result.error_kind) == (False, "not_configured")
            assert expected in result.text
            with pytest.raises(McpServerUnavailable):
                await manager.tools(server)
        assert sum(connectors.opens.values()) == 0
    finally:
        await manager.close()


async def test_close_leaves_no_pending_tasks_and_refuses_later_calls():
    manager, connectors = make_manager({"a": {"command": "x"}, "b": {"command": "x"}},
                                       {"a": make_fake_server, "b": lambda: make_paged_server(["t0"])})
    await manager.call("a", "read_thing", {"path": "x"})
    await manager.tools("b")
    # A request still running on the server side when we close.
    assert (await manager.call("a", "slow", {"seconds": 30}, timeout=0.1)).error_kind == "timeout"
    assert other_tasks(), "the owner tasks should be running before close()"
    await manager.close()
    assert other_tasks() == []
    after = await manager.call("a", "read_thing", {"path": "x"})
    assert (after.ok, after.error_kind) == (False, "not_configured") and "shut down" in after.text
    assert connectors.opens == {"a": 1, "b": 1}
    assert other_tasks() == []


async def test_reconnects_once_after_a_dropped_connection():
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        assert (await manager.call("fake", "read_thing", {"path": "1"})).ok
        connectors.drop("fake")
        await asyncio.sleep(0.05)  # let the transport's failure reach the owner task
        view = await manager.view()
        assert view["servers"][0]["connected"] is False
        assert "ConnectionResetError: the test dropped the connection" in view["servers"][0]["connect_error"]

        again = await manager.call("fake", "read_thing", {"path": "2"})
        assert (again.ok, again.text) == (True, "read 2")
        assert connectors.opens["fake"] == 2
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_at_most_one_connection_attempt_per_call():
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    connectors.refuse["fake"] = "server down"
    try:
        for expected_opens in (1, 2):
            result = await manager.call("fake", "read_thing", {"path": "x"})
            assert (result.ok, result.error_kind) == (False, "not_connected")
            assert result.text.startswith("Error: server fake is not connected: ConnectionRefusedError: server down")
            assert connectors.opens["fake"] == expected_opens
    finally:
        await manager.close()


async def test_a_connection_lost_mid_call_is_not_retried():
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        dispatched = asyncio.Event()
        call = asyncio.create_task(
            manager.call("fake", "slow", {"seconds": 30}, timeout=20, on_dispatch=dispatched.set))
        await dispatched.wait()
        await asyncio.sleep(0.05)
        connectors.drop("fake")
        result = await asyncio.wait_for(call, timeout=5)
        assert (result.ok, result.error_kind) == (False, "connection_lost")
        assert "whether the tool ran is unknown" in result.text
        # It may have run, so it was not sent again.
        assert connectors.opens["fake"] == 1
        # The next call reconnects.
        assert (await manager.call("fake", "read_thing", {"path": "z"})).ok
        assert connectors.opens["fake"] == 2
    finally:
        await manager.close()


async def test_a_dead_connection_is_replaced_before_sending():
    """If the owner task is already gone, the request never left: one
    reconnect, then one send."""
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        await manager.tools("fake")
        conn = manager._conns["fake"]
        connectors.drop("fake")
        await asyncio.wait({conn.task})
        result = await manager.call("fake", "read_thing", {"path": "q"})
        assert (result.ok, result.text) == (True, "read q")
        assert connectors.opens["fake"] == 2
    finally:
        await manager.close()


async def test_concurrent_calls_share_one_connection():
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        results = await asyncio.gather(*(manager.call("fake", "read_thing", {"path": str(i)}) for i in range(4)))
        assert [r.text for r in results] == [f"read {i}" for i in range(4)]
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()


async def test_an_interrupted_call_propagates_and_keeps_the_connection():
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        dispatched = asyncio.Event()
        call = asyncio.create_task(
            manager.call("fake", "slow", {"seconds": 30}, timeout=20, on_dispatch=dispatched.set))
        await dispatched.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert (await manager.call("fake", "read_thing", {"path": "after"})).ok
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()
    assert other_tasks() == []


def test_interrupt_wording_never_claims_a_stop():
    sent = interrupted_call_text("github")
    assert sent.startswith("Interrupted by the user while running.")
    assert "may already have reached github" in sent and "may still complete there" in sent
    assert "stopped." not in sent and "was stopped" not in sent
    assert interrupted_call_text("github", dispatched=False) == (
        "Interrupted by the user before the request was sent to github; the tool did not run.")


async def test_a_dotted_tool_is_offered_sanitized_and_called_by_its_own_name():
    # call_namespaced (which mapped the sanitized name back through the
    # server's listing at call time) is gone: it reached whichever tool
    # held the name then (review round 12, conf3). The harness calls the
    # frozen tool by its own name, and listing() gives every listed name.
    srv = FastMCP("dotted")

    @srv.tool(name="search.code")
    def search(q: str) -> str:
        return f"found {q}"

    manager, connectors = make_manager({"gh": {"command": "x"}}, {"gh": lambda: srv})
    try:
        specs = await manager.tools("gh")
        assert [(s.name, s.namespaced) for s in specs] == [("search.code", "mcp__gh__search_code")]
        listing = await manager.listing("gh")
        assert listing.offered == specs and listing.listed_names == ["search.code"]
        assert listing.skipped == [] and listing.cut is None
        result = await manager.call("gh", "search.code", {"q": "x"})
        assert (result.ok, result.text) == (True, "found x")
        sanitized = await manager.call("gh", "search_code", {"q": "x"})
        assert (sanitized.ok, sanitized.error_kind) == (False, "unknown_tool")
        missing = await manager.call("gh", "gone", {})
        assert (missing.ok, missing.error_kind) == (False, "unknown_tool")
        assert connectors.opens["gh"] == 1
    finally:
        await manager.close()


async def test_a_changed_entry_reconnects_and_a_disabled_one_is_closed():
    state = {"servers": {"fake": {"command": "x", "auto_approve": []}}}
    connectors = FakeConnectors({"fake": make_fake_server})
    manager = McpClientManager(lambda: load_mcp_config(json.dumps({"mcpServers": state["servers"]}), {}),
                               connector=connectors)
    try:
        assert (await manager.call("fake", "read_thing", {"path": "1"})).ok
        # A changed command is a different connection. (Until review round
        # 26 an auto_approve-only edit reconnected too, cutting the calls
        # other sessions had running; test_harness_r26_coordinator.py.)
        state["servers"] = {"fake": {"command": "y", "auto_approve": ["read_thing"]}}
        specs = await manager.tools("fake")
        assert connectors.opens["fake"] == 2
        assert next(s for s in specs if s.name == "read_thing").auto_approved is True

        state["servers"] = {"fake": {"command": "x", "enabled": False}}
        view = await manager.view()
        assert view["servers"][0]["connected"] is False
        assert manager._conns == {}
        assert other_tasks() == []
    finally:
        await manager.close()


async def test_a_server_that_never_finishes_connecting_times_out():
    @asynccontextmanager
    async def hanging(config):
        await asyncio.sleep(3600)
        yield None  # pragma: no cover

    manager = McpClientManager(loader_for({"slow": {"command": "x"}}), connector=hanging, connect_timeout=0.2)
    try:
        result = await manager.call("slow", "anything", {})
        assert (result.ok, result.error_kind) == (False, "not_connected")
        assert "did not finish connecting within 0.2 s" in result.text
        assert other_tasks() == []
    finally:
        await manager.close()


# ------------------------------------------------------ default connector


async def test_default_connector_stdio_passes_only_the_configured_env(monkeypatch):
    captured = {}

    @asynccontextmanager
    async def fake_stdio_client(params, errlog=None):
        captured["params"] = params
        raise ConnectionRefusedError("stop before spawning anything")
        yield  # pragma: no cover

    monkeypatch.setattr(mc, "stdio_client", fake_stdio_client)
    monkeypatch.setenv("BACKEND_ONLY_SECRET", "must-not-reach-the-child")
    cfg = parse({"gh": {"command": "npx", "args": ["-y", "server"], "cwd": "/tmp",
                        "env": {"GITHUB_TOKEN": "${GH}"}}}, {"GH": "gh-value-123456"}).servers[0]
    with pytest.raises(ConnectionRefusedError):
        async with mc.default_connector(cfg):
            pass  # pragma: no cover
    params = captured["params"]
    assert (params.command, params.args, params.cwd) == ("npx", ["-y", "server"], "/tmp")
    # Only the resolved configured env and the folders of installed programs;
    # the SDK merges its own safe defaults (HOME, LOGNAME, SHELL, TERM, USER).
    assert params.env.pop("PATH") == search_path(os.environ["PATH"])
    assert params.env == {"GITHUB_TOKEN": "gh-value-123456"}


async def test_default_connector_http_puts_headers_and_timeouts_on_the_client(monkeypatch):
    captured = {}

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None, terminate_on_close=True):
        captured["url"], captured["client"] = url, http_client
        raise ConnectionRefusedError("stop before any request")
        yield  # pragma: no cover

    monkeypatch.setattr(mc, "streamable_http_client", fake_streamable_http_client)
    cfg = parse({"docs": {"url": "https://docs.example.com/mcp",
                          "headers": {"Authorization": "Bearer ${DOCS}"}}}, {"DOCS": "docs-value-123"}).servers[0]
    with pytest.raises(ConnectionRefusedError):
        async with mc.default_connector(cfg):
            pass  # pragma: no cover
    client: httpx.AsyncClient = captured["client"]
    assert captured["url"] == "https://docs.example.com/mcp"
    assert client.headers["Authorization"] == "Bearer docs-value-123"
    assert client.timeout == httpx.Timeout(30, read=300)
    # Where a redirect may take these headers: test_harness_r16_mcp.py, last test.
    assert client.is_closed


# ------------------------------------------- redaction, retries, reuse


def make_echo_server() -> FastMCP:
    srv = FastMCP("echo")

    @srv.tool()
    def echo(text: str) -> str:
        """Returns its input."""
        return text

    @srv.tool()
    def fail(text: str) -> str:
        """Fails with its input as the message."""
        raise ValueError(text)

    return srv


async def test_tool_output_scrubs_credentials_but_not_literal_env_settings():
    servers = {
        "local": {"command": "x", "env": {"ROOT": "/opt/project/root", "TOKEN": "${TOK}"}},
        "remote": {"url": "https://h.example.com/mcp?key=query-secret-1",
                   "headers": {"Authorization": "Bearer hdr-literal-secret"}},
    }
    manager, _ = make_manager(servers, {"local": make_echo_server, "remote": make_echo_server},
                              {"TOK": "tok-environ-secret-1"})
    try:
        out = await manager.call("local", "echo", {"text": "/opt/project/root/a.txt tok-environ-secret-1"})
        # The path the server was configured with stays readable; the ${VAR} value does not.
        assert out.text == "/opt/project/root/a.txt [redacted]"
        failed = await manager.call("local", "fail", {"text": "/opt/project/root/b tok-environ-secret-1"})
        assert failed.ok is False
        assert failed.text == "Error: Error executing tool fail: /opt/project/root/b [redacted]"

        remote = await manager.call("remote", "echo",
                                    {"text": "x hdr-literal-secret query-secret-1 Bearer hdr-literal-secret"})
        assert remote.text == "x [redacted] [redacted] [redacted]"
    finally:
        await manager.close()


async def test_a_request_that_never_left_is_sent_again_on_one_new_connection(monkeypatch):
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        assert (await manager.call("fake", "read_thing", {"path": "warm"})).ok
        real_send = manager._send
        attempts = []

        async def refuse_first_send(conn, session, tool, args, seconds):
            attempts.append(tool)
            if len(attempts) == 1:
                raise mc._NotSent()
            return await real_send(conn, session, tool, args, seconds)

        monkeypatch.setattr(manager, "_send", refuse_first_send)
        result = await manager.call("fake", "read_thing", {"path": "again"})
        assert (result.ok, result.text) == (True, "read again")
        assert attempts == ["read_thing", "read_thing"]
        assert connectors.opens["fake"] == 2
    finally:
        await manager.close()


async def test_a_call_that_already_connected_does_not_connect_twice(monkeypatch):
    manager, connectors = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})

    async def never_sent(conn, session, tool, args, seconds):
        raise mc._NotSent()

    monkeypatch.setattr(manager, "_send", never_sent)
    try:
        result = await manager.call("fake", "read_thing", {"path": "cold"})
        assert (result.ok, result.error_kind) == (False, "not_connected")
        assert "closed before the request could be sent" in result.text
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()


async def test_a_refused_write_counts_as_never_sent():
    manager, _ = make_manager({"fake": {"command": "x"}}, {"fake": make_fake_server})
    try:
        await manager.tools("fake")
        conn = manager._conns["fake"]

        class ClosedSession:
            async def call_tool(self, *args, **kwargs):
                raise anyio.ClosedResourceError

        with pytest.raises(mc._NotSent):
            await manager._send(conn, ClosedSession(), "read_thing", {}, 1.0)
    finally:
        await manager.close()


async def test_an_interrupted_connect_is_reused_not_restarted():
    connectors = FakeConnectors({"fake": make_fake_server})

    @asynccontextmanager
    async def slow_connector(config):
        await asyncio.sleep(0.2)
        async with connectors(config) as session:
            yield session

    manager = McpClientManager(loader_for({"fake": {"command": "x"}}), connector=slow_connector)
    try:
        dispatched = asyncio.Event()
        first = asyncio.create_task(manager.call("fake", "read_thing", {"path": "1"}, on_dispatch=dispatched.set))
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # Cancelled while connecting: nothing was sent.
        assert not dispatched.is_set()
        second = await manager.call("fake", "read_thing", {"path": "2"})
        assert (second.ok, second.text) == (True, "read 2")
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_close_during_a_reconnect_leaks_no_connection():
    """close() can land while a call is still closing the previous
    connection; the call must not open a new one after close()."""
    state = {"servers": {"fake": {"command": "x"}}}
    connectors = FakeConnectors({"fake": make_fake_server})

    @asynccontextmanager
    async def slow_to_close(config):
        async with connectors(config) as session:
            yield session
            await asyncio.sleep(0.2)

    manager = McpClientManager(lambda: load_mcp_config(json.dumps({"mcpServers": state["servers"]}), {}),
                               connector=slow_to_close)
    assert (await manager.call("fake", "read_thing", {"path": "1"})).ok
    # A changed command forces a reconnect (an auto_approve-only edit no
    # longer does: review round 26).
    state["servers"] = {"fake": {"command": "y"}}
    call = asyncio.create_task(manager.call("fake", "read_thing", {"path": "2"}))
    await asyncio.sleep(0.05)  # the call is now waiting for the old connection to close
    await manager.close()
    result = await call
    assert (result.ok, result.error_kind) == (False, "not_connected") and "shut down" in result.text
    assert connectors.opens["fake"] == 1
    assert other_tasks() == []
