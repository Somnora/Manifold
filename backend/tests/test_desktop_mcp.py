"""Desktop entrypoint dispatch: `manifold-backend --mcp` runs the MCP bridge.

The frozen binary doubles as the MCP stdio server so an installed app is
enough to wire an agent up - no dev checkout. In --mcp mode stdin/stdout
are the PROTOCOL channel, so the parent watchdog (reads stdin) and the
startup banner (writes stdout) must never run there.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import desktop
from app import mcp_server

WATCH = desktop._watch_bridge_parent


@pytest.fixture(autouse=True)
def bridge_as_it_was(monkeypatch):
    """run_mcp tells the bridge to look for the app; other tests give it one."""
    monkeypatch.setattr(mcp_server, "the_app", None)


@pytest.fixture(autouse=True)
def watched(monkeypatch):
    """The thread that asks for the parent process would go on after its test,
    and end the tests with this process's own parent."""
    calls = []
    monkeypatch.setattr(desktop, "_watch_bridge_parent", lambda: calls.append(True))
    return calls


def test_mcp_flag_routes_to_bridge(monkeypatch, watched):
    called = []
    monkeypatch.setattr(mcp_server, "main", lambda: called.append("mcp"))
    # uvicorn is imported lazily inside main()'s server branch (Phase
    # 106), so patch it at the source module - the late import resolves
    # to the same patched attribute.
    monkeypatch.setattr("uvicorn.Server.run",
                        lambda *a, **k: called.append("uvicorn"))
    monkeypatch.setattr(desktop.sys, "argv", ["manifold-backend", "--mcp"])
    # Phase 78: run_mcp falls back to reading MANIFOLD_API_TOKEN from the
    # real DATA_ROOT/.env when unset. Pre-set it so a test never touches
    # (or leaks) the developer's own .env.
    monkeypatch.setenv("MANIFOLD_API_TOKEN", "test-token-not-real")

    desktop.main()
    assert called == ["mcp"] and watched == [True]


def test_mcp_mode_skips_the_stdin_watchdog(monkeypatch):
    """The watchdog reads stdin; in MCP mode that would eat protocol frames."""
    monkeypatch.setenv("MANIFOLD_PARENT_WATCHDOG", "1")
    monkeypatch.setenv("MANIFOLD_API_TOKEN", "test-token-not-real")
    monkeypatch.setattr(mcp_server, "main", lambda: None)
    watchdog = []
    monkeypatch.setattr(
        desktop, "_watch_parent", lambda running: watchdog.append(True))
    monkeypatch.setattr(desktop.sys, "argv", ["manifold-backend", "--mcp"])

    desktop.main()
    assert watchdog == []


def test_mcp_mode_points_bridge_at_the_app_port(monkeypatch, tmp_path):
    """The bridge goes where the app answers, with the token in its .env, but
    an explicit value (bridging to a backend elsewhere) is never overridden."""
    monkeypatch.setattr("app.config.DATA_ROOT", tmp_path)
    monkeypatch.setattr(desktop, "PORT", 0)
    monkeypatch.delenv("MANIFOLD_MOCK", raising=False)
    for name in ("MANIFOLD_API_URL", "MANIFOLD_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(mcp_server, "main", lambda: None)

    desktop.run_mcp()
    assert mcp_server.the_app() == ("http://127.0.0.1:8000", "")
    # Asked before each call: the app starts for the first time, or again on
    # another port.
    (tmp_path / ".env").write_text("MANIFOLD_API_TOKEN=made-up\n")
    (tmp_path / "running.json").write_text('{"url": "http://127.0.0.1:8001", "pid": 1}')
    assert mcp_server.the_app() == ("http://127.0.0.1:8001", "made-up")
    monkeypatch.setattr(desktop, "PORT", 8123)          # MANIFOLD_PORT
    assert mcp_server.the_app()[0] == "http://127.0.0.1:8123"

    monkeypatch.setenv("MANIFOLD_API_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("MANIFOLD_API_TOKEN", "of-the-other")
    desktop.run_mcp()
    assert mcp_server.the_app() == ("http://127.0.0.1:9999", "of-the-other")


def test_default_mode_still_serves(monkeypatch, tmp_path):
    served = []

    def serve(server, sockets):
        server.started = True
        served.extend(s.getsockname() for s in sockets)
    monkeypatch.setattr("uvicorn.Server.run", serve)
    monkeypatch.setattr(desktop.sys, "argv", ["manifold-backend"])
    # Stub the factory: this test pins the DISPATCH (default mode serves),
    # not app construction - and since Phase 78 a real create_default_app
    # would generate an API token into the developer's own .env.
    monkeypatch.setattr("app.main.create_default_app", lambda: object())
    monkeypatch.setattr("app.config.DATA_ROOT", tmp_path)
    monkeypatch.setattr(desktop, "PORT", 0)
    monkeypatch.setenv("MANIFOLD_PORT", "")     # put back afterwards
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setattr("app.address.PORTS", [port])
    monkeypatch.setattr("app.address.USUAL_PORT", port)
    desktop.main()
    assert served == [("127.0.0.1", port)]
    assert os.environ["MANIFOLD_PORT"] == str(port)


def test_a_backend_that_could_not_start_says_so(monkeypatch, tmp_path):
    """uvicorn returns normally when the app's own start-up fails (an invalid
    policy.yaml, say); the exit code is all a script gets to see."""
    monkeypatch.setattr("uvicorn.Server.run", lambda server, sockets: None)
    monkeypatch.setattr("app.config.DATA_ROOT", tmp_path)
    monkeypatch.setattr("app.address.PORTS", [0])
    monkeypatch.setattr("app.address.USUAL_PORT", 0)
    monkeypatch.setattr(desktop, "PORT", 0)
    monkeypatch.setenv("MANIFOLD_PORT", "")
    monkeypatch.setattr(desktop.sys, "argv", ["manifold-backend"])
    monkeypatch.setattr("app.main.create_default_app", lambda: SimpleNamespace(state=SimpleNamespace()))
    with pytest.raises(SystemExit) as stopped:
        desktop.main()
    assert stopped.value.code == 3


# -- Phase 106: the bridge stays thin at the ENTRY layer too ------------------


def test_desktop_entry_has_no_module_scope_server_imports():
    """The --mcp and --doctor paths pay for every module-scope import in
    desktop.py. The server graph (uvicorn, app.main -> fastapi, asyncssh,
    boto3) is ~2.5s of imports and ~76 dylib loads per spawn - the exact
    workload macOS re-assesses on fresh onefile extractions, which stalled
    a Claude Desktop handshake past its deadline. Server imports must stay
    inside main()'s server branch."""
    import ast
    from pathlib import Path

    import desktop

    tree = ast.parse(Path(desktop.__file__).read_text())
    module_imports: set[str] = set()
    for node in tree.body:   # module scope ONLY, not function bodies
        if isinstance(node, ast.Import):
            module_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            module_imports.add(node.module or "")
    banned = {"uvicorn", "app.main", "app", "fastapi"}
    offending = {m for m in module_imports
                 if m in banned or m.startswith("app.")}
    assert not offending, (
        f"server-graph imports at desktop.py module scope: {offending}")


def test_bridge_parent_watch_exits_on_reparent():
    """SIGKILL on the onefile bootloader cannot reach the python child, so
    the bridge polls its parent and exits when the chain above it died."""
    import threading

    alive = [True, True, False]     # parent dies on the third poll
    exited = threading.Event()
    WATCH(
        parent_alive=lambda: alive.pop(0) if alive else False,
        exit_fn=exited.set,
        poll_seconds=0.01,
    )
    assert exited.wait(timeout=2.0), "watch thread never called exit"


def test_agent_flag_routes_to_agent_cli_with_forwarded_args(monkeypatch, tmp_path):
    from app import agent_cli

    seen = []
    monkeypatch.setattr(agent_cli, "main", lambda argv=None: seen.append(argv))
    monkeypatch.setattr("uvicorn.Server.run", lambda *a, **k: seen.append("uvicorn"))
    monkeypatch.setattr("app.config.DATA_ROOT", tmp_path)
    monkeypatch.setattr(desktop, "PORT", 0)
    monkeypatch.delenv("MANIFOLD_API_URL", raising=False)
    monkeypatch.setenv("MANIFOLD_API_TOKEN", "test-token-not-real")
    monkeypatch.setenv("MANIFOLD_PARENT_WATCHDOG", "1")
    watchdog = []
    monkeypatch.setattr(desktop, "_watch_parent", lambda running: watchdog.append(True))
    monkeypatch.setattr(
        desktop.sys,
        "argv",
        ["manifold-backend", "--agent", "--no-workspace", "-p", "--mcp", "--json"],
    )

    desktop.main()
    assert seen == [["--no-workspace", "-p", "--mcp", "--json"]]
    assert watchdog == []
    assert os.environ["MANIFOLD_API_URL"] == "http://127.0.0.1:8000"


def test_bridge_parent_watch_stays_quiet_while_parent_lives():
    import time

    calls, alive = [], [True]
    WATCH(
        parent_alive=lambda: alive[0],
        exit_fn=lambda: calls.append("exit"),
        poll_seconds=0.01,
    )
    time.sleep(0.1)
    assert calls == []
    alive[0] = False            # or the thread goes on until the tests end


def test_the_bridge_ends_without_a_traceback(tmp_path):
    """What PyInstaller's program runs at its end, after a real session: the
    client closes stdin."""
    at_the_end = ("import sys; sys.stdout.flush(); (sys.__stdout__.flush "
                  "if sys.__stdout__ is not sys.stdout else (lambda: None))()")
    done = subprocess.run(
        [sys.executable, "-c", f"import desktop; desktop.run_mcp(); {at_the_end}"],
        input=b"", capture_output=True, timeout=60,
        cwd=Path(desktop.__file__).parent,
        env={**os.environ, "HOME": str(tmp_path), "MANIFOLD_DATA_DIR": str(tmp_path),
             "MANIFOLD_API_URL": "http://127.0.0.1:9"})
    assert done.returncode == 0, done.stderr.decode()
    assert b"Traceback" not in done.stderr and done.stdout == b""
