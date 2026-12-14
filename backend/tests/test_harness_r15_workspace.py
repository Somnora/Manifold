"""Phase 119 review round 15: the workspace fixer's findings.

conf0  An MCP server whose process has exited still counted as connected.
       With the real stdio transport, the server's stdout ending does not
       end the session context, so the connection's `alive` stayed True:
       GET /harness/mcp-servers said `connected: true` with the dead
       process's tool list, refresh=true did not reconnect it, and a run
       that needed the server's listing kept the dead connection's (cut)
       list. Class: a cached connection trusted without being checked.
       A connection opened earlier is now asked (an MCP ping) before its
       listing is trusted or it is reported as connected.

conf2  GPU box: a login profile that turns on `shopt -s cdable_vars` made
       `cd HOME && cat .secret` read the box's home folder without asking
       (the jail judged `HOME` as a folder inside the workspace). Class: a
       shell option the profile left on changes what the judged command
       means. The line after the profile now turns off every bash option
       that changes how cd, globs, words or command names resolve.

conf5  Text only (the guide and two comments): no test.

Nothing here opens SSH, runs Docker or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir. One MCP
test starts a real stdio server process (this Python), and stops it.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_client_server_memory_streams

from app.harness import workspace as ws
from app.harness.mcp_client import McpClientManager, load_mcp_config
from tests.harness_support import isolate_home, make_git_repo, make_tool_context, tool_session
from tests.test_harness_mcp_client import loader_for, make_fake_server, other_tasks
from tests.test_harness_r2_workspace import remote_adapter
from tests.test_harness_r5_workspace import REMOTE_REGISTRY, _shell, assert_free, real

SID = "hs_r15ws"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# =============================================================================
# conf0: a server that ended is not reported as connected, and is reconnected
# =============================================================================


class EndingConnectors:
    """In-memory servers that can end the way a stdio server process does:
    the server side goes away and its streams close, but the connector's
    own context stays open, so nothing ends the client's session context.
    (FakeConnectors.drop() fails the connector's task group instead, which
    the real stdio transport does not do when its process exits.)"""

    def __init__(self, factory) -> None:
        self.factory = factory
        self.opens = 0
        self._scopes: list[anyio.CancelScope] = []

    def end_server(self) -> None:
        """The newest connection's server exits."""
        self._scopes[-1].cancel()

    @asynccontextmanager
    async def __call__(self, config):
        self.opens += 1
        server = self.factory()
        low = server._mcp_server if isinstance(server, FastMCP) else server
        scope = anyio.CancelScope()
        self._scopes.append(scope)
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            server_read, server_write = server_streams

            async def serve() -> None:
                with scope:
                    await low.run(server_read, server_write, low.create_initialization_options())
                # As when a process exits: its pipes close.
                await server_write.aclose()
                await server_read.aclose()

            async with anyio.create_task_group() as tg:
                tg.start_soon(serve)
                async with ClientSession(*client_streams) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()


def _manager(**kwargs):
    connectors = EndingConnectors(make_fake_server)
    manager = McpClientManager(loader_for({"fake": {"command": "x"}}),
                               connector=connectors, **kwargs)
    return manager, connectors


async def _end_and_settle(manager, connectors) -> None:
    connectors.end_server()
    await asyncio.sleep(0.1)
    # The trap this round is about: the session context did not end, so
    # without a check the connection still looks alive.
    assert manager._conns["fake"].alive


async def test_conf0_a_server_that_ended_is_not_reported_as_connected():
    manager, connectors = _manager()
    try:
        await manager.listing("fake")
        await _end_and_settle(manager, connectors)
        entry = (await manager.view())["servers"][0]
        # Before the fix: connected True, with the ended server's tools.
        assert entry["connected"] is False, entry
        assert entry["tools"] is None and entry["listing_note"] is None
        assert entry["connect_error"], entry
        assert connectors.opens == 1          # a view without refresh starts nothing
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_refresh_reconnects_a_server_that_ended():
    manager, connectors = _manager()
    try:
        await manager.listing("fake")
        await _end_and_settle(manager, connectors)
        entry = (await manager.view(refresh=True))["servers"][0]
        # Before the fix: no new connection (opens stayed 1).
        assert connectors.opens == 2
        assert entry["connected"] is True and entry["tools"], entry
    finally:
        await manager.close()
    assert other_tasks() == []


@pytest.mark.parametrize("method", ["listing", "tools"])
async def test_conf0_a_listing_is_read_again_after_the_server_ended(method):
    manager, connectors = _manager()
    try:
        await getattr(manager, method)("fake")
        await _end_and_settle(manager, connectors)
        await getattr(manager, method)("fake")
        # Before the fix: the ended connection's list was handed back.
        assert connectors.opens == 2
        assert manager._conns["fake"].alive
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_a_live_server_is_reported_connected_and_not_reopened():
    manager, connectors = _manager()
    try:
        await manager.listing("fake")
        await manager.listing("fake")
        entry = (await manager.view(refresh=True))["servers"][0]
        assert entry["connected"] is True and entry["tools"]
        assert connectors.opens == 1
        assert (await manager.call("fake", "read_thing", {"path": "a"})).ok
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_conf0_a_server_that_does_not_answer_in_time_is_unknown_not_dropped():
    """A busy or stuck server that does not answer the check in time: its
    connection is kept (stopping it would cut calls in flight), and
    `connected` says it cannot be told (null), never true or false."""
    manager, connectors = _manager(ping_timeout=0.2)
    try:
        await manager.listing("fake")
        session = manager._conns["fake"].session

        async def never_answers():
            await asyncio.sleep(3600)

        session.send_ping = never_answers
        slow = asyncio.create_task(manager.call("fake", "slow", {"seconds": 0.6}))
        await asyncio.sleep(0.05)
        entry = (await manager.view(refresh=True))["servers"][0]
        assert entry["connected"] is None, entry
        assert entry["tools"] and entry["connect_error"] is None
        listing = await manager.listing("fake")          # still the same connection
        assert listing.listed_names and connectors.opens == 1
        result = await slow
        assert (result.ok, result.text) == (True, "late"), result.text
    finally:
        await manager.close()
    assert other_tasks() == []


STDIO_SERVER = '''
import os, sys, threading
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
import anyio

low = Server("srv")

@low.list_tools()
async def list_tools():
    # Exits shortly after answering, as a crashed or upgraded server would.
    threading.Timer(0.3, lambda: os._exit(0)).start()
    return [types.Tool(name="fs.read", inputSchema={"type": "object", "properties": {}})]

async def main():
    with open(sys.argv[1], "a") as f:
        f.write(f"{os.getpid()}\\n")
    async with stdio_server() as (r, w):
        await low.run(r, w, low.create_initialization_options())

anyio.run(main)
'''


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_gone(pids: list[int]) -> None:
    deadline = time.monotonic() + 10
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert not any(_alive(p) for p in pids), "the server process did not exit"


async def test_conf0_a_real_stdio_server_that_exited_is_reconnected(tmp_path):
    """The real transport (default connector): the server process exits by
    itself after listing; the next listing must start a new one."""
    script = tmp_path / "server.py"
    script.write_text(STDIO_SERVER)
    pids_file = tmp_path / "pids.txt"
    servers = {"srv": {"command": sys.executable, "args": ["-I", str(script), str(pids_file)]}}
    manager = McpClientManager(lambda: load_mcp_config(json.dumps({"mcpServers": servers}), {}))

    def pids() -> list[int]:
        return [int(x) for x in pids_file.read_text().split()] if pids_file.exists() else []

    try:
        first = await manager.listing("srv")
        assert first.listed_names == ["fs.read"]
        await _wait_gone(pids())
        entry = (await manager.view())["servers"][0]
        # Before the fix: connected True for a process that had exited.
        assert entry["connected"] is False, entry
        second = await manager.listing("srv")
        assert second.listed_names == ["fs.read"]
        assert len(pids()) == 2, "the exited server was not reconnected"
    finally:
        await manager.close()
        for pid in pids():
            if _alive(pid):
                os.kill(pid, 9)


# =============================================================================
# conf2: shell options the box's login profile turns on are turned off again
# =============================================================================

# Every option the line after the profile resets, turned on by a profile.
# An option this bash does not have (bash 3.2 has no globstar or autocd)
# is skipped by shopt, which goes on with the others.
OPTIONS_PROFILE = ("shopt -s cdable_vars autocd cdspell dotglob extglob failglob globstar "
                   "nocaseglob nocasematch nullglob expand_aliases 2>/dev/null\n"
                   "set -f -k -P -o posix\n")


def _box(tmp_path, profile: str):
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    (conn.home / ".secret").write_text("HOMECANARY\n")
    (conn.home / ".bash_profile").write_text(profile)
    return root, adapter, conn


async def _run_remote(adapter, tmp_path, command):
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    prepared = await _shell(REMOTE_REGISTRY, ctx, command)
    return prepared, await REMOTE_REGISTRY.execute(prepared, ctx)


@pytest.mark.parametrize("command", ["cd HOME && cat .secret", "cd HOME; ls -a",
                                     "cd TMPDIR && ls -a"])
async def test_conf2_cdable_vars_cannot_move_a_free_read_out_of_the_workspace(tmp_path,
                                                                              command):
    _, adapter, _ = _box(tmp_path, "shopt -s cdable_vars\n")
    prepared, output = await _run_remote(adapter, tmp_path, command)
    assert_free(prepared)          # the jail judged `HOME` as a folder in the workspace
    # Before the fix: the box's home folder was read (HOMECANARY / .secret).
    assert "HOMECANARY" not in output.text, output.text
    assert ".secret" not in output.text, output.text
    assert "remote-bin" not in output.text, output.text      # TMPDIR's listing


async def test_conf2_every_reset_option_is_off_after_the_profile(tmp_path):
    _, adapter, _ = _box(tmp_path, OPTIONS_PROFILE)
    result = await adapter.shell("shopt; set -o", timeout=20)
    assert result.exit_code == 0, result.stderr
    state = dict(line.split()[:2] for line in result.stdout.splitlines() if line.strip())
    names = ["cdable_vars", "autocd", "cdspell", "dotglob", "extglob", "failglob", "globstar",
             "nocaseglob", "nocasematch", "nullglob", "expand_aliases",
             "noglob", "keyword", "physical", "posix"]
    on = [name for name in names if state.get(name) == "on"]
    assert on == [], f"still on after the profile: {on}"
    assert state["cdable_vars"] == "off"       # listed by every bash


async def test_conf2_the_reset_options_change_what_the_command_does(tmp_path):
    """Behaviour, not just the option list: a word `NAME=value` stays an
    argument (set -k would move it into the environment), and `cd link/..`
    stays in the workspace (set -P would follow the link out of it)."""
    root, adapter, _ = _box(tmp_path, OPTIONS_PROFILE)
    outside = tmp_path / "outside" / "inner"
    outside.mkdir(parents=True)
    (root / "lnk").symlink_to(outside)
    result = await adapter.shell('echo FOO=bar; cd lnk/.. && printf "%s" "$PWD"', timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout == f"FOO=bar\n{root}", result.stdout


async def test_conf2_the_reset_survives_errexit_and_a_shopt_without_some_options(tmp_path):
    """bash 3.2 has no globstar or autocd: shopt fails for those names, and
    a profile's `set -e` must not turn that into a command that never ran."""
    _, adapter, _ = _box(tmp_path, "set -e\nshopt -s cdable_vars\n")
    result = await adapter.shell("cd HOME 2>/dev/null || echo no-folder-HOME; echo ran",
                                 timeout=20)
    assert result.exit_code == 0, (result.exit_code, result.stderr)
    assert result.stdout == "no-folder-HOME\nran\n", result.stdout
    assert result.start_unseen is None


async def test_conf2_an_ordinary_profile_and_command_are_unchanged(tmp_path):
    root, adapter, _ = _box(tmp_path, 'export GREETING=hi\n')
    result = await adapter.shell('printf "%s %s" "$GREETING" "$PWD"; ls', timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout == f"hi {root}README.md\n", result.stdout
    assert result.stderr == ""


def test_conf2_the_reset_is_the_first_thing_on_the_line_after_the_profile():
    """On line 1, so the options that change how bash PARSES (extglob,
    expand_aliases) are off for every line after it; also in Docker's
    login shell, which uses the same line."""
    first = ws.without_injection("ls", cwd="/w").split("\n")[0]
    assert first.startswith(ws.RESET_SHELL_OPTIONS + "; ")
    for name in ("cdable_vars", "expand_aliases", "extglob", "posix"):
        assert name in ws.RESET_SHELL_OPTIONS
