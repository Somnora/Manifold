"""Phase 596: the app is updated while a coding agent has a session open.

The packed bridge reads its modules from its own file. After an update another
file is there, and a module that is loaded only then cannot be read. On the
owner's Mac every tool of a session failed for 30 hours, until it was
reconnected: "Error -3 while decompressing data: incorrect header check".
"""

import ast
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import desktop
from app import mcp_server

# The packed program's --mcp, from source. Once the file `updated` is there, no
# module can be loaded any more, as from a program that was replaced.
BRIDGE = """
import os, sys, zlib
class Replaced:
    def find_spec(self, name, path=None, target=None):
        if os.path.exists(os.environ["UPDATED"]):
            with open(os.environ["UPDATED"], "a", encoding="utf-8") as late:
                late.write(name + chr(10))
            raise zlib.error("Error -3 while decompressing data: incorrect header check")
sys.meta_path.insert(0, Replaced())
import desktop
from app import mcp_server
mcp_server.RESTART_SECONDS = 0.2        # the last call finds no app
desktop.run_mcp()
"""


class App(http.server.BaseHTTPRequestHandler):
    """As much of Manifold as these calls need."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.rfile.read(int(self.headers.get("content-length") or 0))
        said = json.dumps({"mock": True, "version": "99.0.0", "instances": [], "stdout": "hi",
                           "launch": {"id": "l1", "status": "failed"}, "settled": True}).encode()
        self.send_response(500 if "/storage/" in self.path else 200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(said)))
        self.end_headers()
        self.wfile.write(said)
    do_POST = do_PUT = do_DELETE = do_GET


@pytest.fixture
def app():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), App)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_a_session_that_is_open_works_after_an_update(app, tmp_path):
    updated, a_file, a_folder = tmp_path / "updated", tmp_path / "a.txt", tmp_path / "folder"
    a_file.write_text("a", encoding="utf-8")
    a_folder.mkdir()
    (a_folder / "b.txt").write_text("b", encoding="utf-8")
    bridge = subprocess.Popen(
        [sys.executable, "-c", BRIDGE], cwd=Path(desktop.__file__).parent, text=True,
        encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=(tmp_path / "log").open("w", encoding="utf-8"),
        env={**os.environ, "HOME": str(tmp_path), "MANIFOLD_DATA_DIR": str(tmp_path),
             "MANIFOLD_API_URL": f"http://localhost:{app.server_port}",
             "MANIFOLD_API_TOKEN": "", "UPDATED": str(updated)})
    asked = 0

    def ask(method: str, **params) -> dict:
        nonlocal asked
        asked += 1
        bridge.stdin.write(json.dumps({"jsonrpc": "2.0", "id": asked, "method": method,
                                       "params": params}) + "\n")
        bridge.stdin.flush()
        while (said := json.loads(bridge.stdout.readline())).get("id") != asked:
            pass
        return said["result"]

    def call(name: str, **arguments) -> str:
        return ask("tools/call", name=name, arguments=arguments)["content"][0]["text"]
    try:
        ask("initialize", protocolVersion="2025-06-18", capabilities={},
            clientInfo={"name": "a-test", "version": "1"})
        bridge.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
        ask("tools/list")
        updated.touch()                 # and nothing was called before it
        first = call("list_instances")
        assert '"instances"' in first
        assert "the backend is v99.0.0" in first, "it hears that it is the older one"
        call("get_skill")
        call("launch_gpu", instance_type="x", region="y", filesystem="", purpose="a test")
        call("wait_for_launch", launch_id="l1", timeout=1)
        call("run_command", instance_id="i", command="true")
        call("upload_file", instance_id="i", local_path=str(a_file), remote_path="/a.txt")
        call("upload_file", instance_id="i", local_path=str(a_folder), remote_path="/folder")
        call("download_file", instance_id="i", remote_path="/a.txt",
             local_path=str(tmp_path / "down.txt"))
        assert "has no argument" in call("list_instances", wrong=1)
        call("no_such_tool")
        assert "timeout" in call("wait_for_launch", launch_id="l1", timeout="soon")
        assert "500" in call("list_persistent_files", filesystem="f")
        app.shutdown()
        app.server_close()
        assert "not running" in call("list_instances")
        assert updated.read_text(encoding="utf-8").split() == [], (
            "loaded after the start: add it to desktop._load_what_comes_late")
    finally:
        bridge.kill()
        bridge.wait(30)
        bridge.stdin.close()
        bridge.stdout.close()


@pytest.mark.parametrize("run, module", [("run_mcp", "mcp_server"), ("run_agent", "agent_cli")])
def test_what_a_function_imports_is_there_at_the_start(run, module, tmp_path):
    """Also what no call of the test above comes to: the terminal agent wants `tty`
    at its first approval."""
    source = Path(desktop.__file__).parent / "app" / f"{module}.py"
    functions = [f for f in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
                 if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    wanted = {name for f in functions for i in ast.walk(f)
              for name in ([a.name for a in i.names] if isinstance(i, ast.Import)
                           else [i.module] if isinstance(i, ast.ImportFrom) else [])}
    wanted -= {"termios", "tty"} if os.name == "nt" else {"msvcrt"}
    wanted -= {"readline"}      # wanted before the first prompt, and only for one
    assert wanted, "it reads something"
    done = subprocess.run(
        [sys.executable, "-c",
         f"import sys, desktop; from app import {module}; {module}.main = lambda *a: "
         f"print([m for m in {sorted(wanted)!r} if m not in sys.modules]); desktop.{run}()"],
        capture_output=True, encoding="utf-8", timeout=60, cwd=Path(desktop.__file__).parent,
        env={**os.environ, "HOME": str(tmp_path), "MANIFOLD_DATA_DIR": str(tmp_path),
             "MANIFOLD_API_URL": "http://127.0.0.1:9", "MANIFOLD_API_TOKEN": "x"})
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


async def test_an_error_after_an_update_says_what_to_do(monkeypatch):
    async def broken(*_args, **_kwargs):
        raise ImportError("cannot read a module")
    monkeypatch.setattr(mcp_server, "_call", broken)
    monkeypatch.setattr(mcp_server, "_my_file", mcp_server._program_file())
    with pytest.raises(Exception) as plain:
        await mcp_server.mcp.call_tool("list_instances", {})
    assert "updated" not in str(plain.value)
    monkeypatch.setattr(mcp_server, "_my_file", (0, 0, 0))
    with pytest.raises(ValueError, match="cannot read a module.*updated or moved.*/mcp"):
        await mcp_server.mcp.call_tool("list_instances", {})


def test_the_bridge_keeps_the_version_it_was_started_with(monkeypatch):
    """The packed program reads it from a folder that the update replaced."""
    monkeypatch.setattr(mcp_server, "_my_version", "")
    monkeypatch.setattr(mcp_server, "_my_file", None)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.3.4")
    mcp_server.load_now()
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.3.5")
    assert mcp_server._bridge_version() == "0.3.4"
