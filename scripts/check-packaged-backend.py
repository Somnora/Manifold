#!/usr/bin/env python3
"""Does the packaged backend start, on this system, as the app starts it?

    python3 scripts/check-packaged-backend.py backend/dist/manifold-backend/manifold-backend

Runs in the release build before the program is packed, on Windows too: the
installer cannot be opened there, so nothing had ever started what is in it.
No key, a data folder and a home folder of its own. About 25 seconds.

One MCP bridge stays open through all of it, as a coding agent keeps one.

Not on Windows it is started with the settings of an app that is opened from
Finder: the PATH of the system, no TERM, no LANG, in the folder "/". What the
app starts must work all the same (Phases 353 and 354), and whoever starts it
in a terminal passes on settings that hide it when it does not.
"""

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

PROGRAM = [os.path.abspath(sys.argv[1]), *sys.argv[2:]]
PROJECT = Path(__file__).resolve().parent.parent / "backend" / "pyproject.toml"
WINDOWS = os.name == "nt"
failed: list[str] = []


def ok(good, what: str, got: object = "") -> None:
    print(f"{'PASS' if good else 'FAIL'}  {what}", flush=True)
    if not good:
        failed.append(what)
        print(f"      got: {got}", flush=True)


class Other(http.server.BaseHTTPRequestHandler):
    """Another program on the usual port, and what it was asked."""
    asked: list[tuple[str, bool]] = []

    def log_message(self, *_) -> None:
        pass

    def do_GET(self) -> None:
        self.asked.append((self.path, "authorization" in self.headers))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"<h1>Another program</h1>")
    do_POST = do_GET


class App:
    """The backend with the pipes that the app's window gives it."""

    def __init__(self, env: dict, log: Path):
        self.process = subprocess.Popen(
            PROGRAM, env={**env, "MANIFOLD_PARENT_WATCHDOG": "1"}, text=True,
            cwd=None if WINDOWS else "/",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log.open("a"))
        self.said = self.process.stdout.readline().strip()     # "" when it ended
        self.url = self.said.rpartition(" ")[2]

    def quit(self) -> int:
        self.process.stdin.write("q")
        self.process.stdin.flush()
        return self.process.wait(100)


class Bridge:
    """An MCP client that asks for the instances."""

    def __init__(self, env: dict, log: Path, program: list[str] = PROGRAM):
        self.log = log
        self.process = subprocess.Popen(
            [*program, "--mcp"], env=env, text=True, encoding="utf-8",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log.open("a"))
        self.asked = 0
        self.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "check", "version": "1"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, message: dict) -> None:
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def ask(self, method: str, params: dict) -> dict:
        self.asked += 1
        self.send({"jsonrpc": "2.0", "id": self.asked, "method": method, "params": params})
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise SystemExit("the bridge ended: "
                                 + self.log.read_text(errors="replace")[-2000:])
            if (answer := json.loads(line)).get("id") == self.asked:
                return answer["result"]

    def instances(self) -> str:
        return self.ask("tools/call", {"name": "list_instances", "arguments": {}}
                        )["content"][0]["text"]


def check_version(app: App) -> None:
    """The number comes from the package's own entry, which the packing can leave out
    without a word. The app then calls itself "unknown" and never hears of a newer one."""
    ours = tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]["version"]
    said = json.loads(urllib.request.urlopen(f"{app.url}/health", timeout=20).read())
    ok(said["version"] == ours, f"it knows that it is version {ours}", said)


def as_from_finder() -> dict:
    kept = {k: os.environ[k] for k in ("USER", "LOGNAME", "TMPDIR") if k in os.environ}
    return {**kept, "SHELL": "/bin/sh", "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}


def install_from_npm(folder: Path, data: Path) -> None:
    """A program in ~/.local/bin that needs a second one from there, as whatever
    npm installs needs `node`. It is an MCP server. Names that nobody has."""
    programs = folder / ".local/bin"
    programs.mkdir(parents=True)
    (programs / "made-up-node").symlink_to(sys.executable)
    server = programs / "made-up-server"
    server.write_text(f"""#!/usr/bin/env made-up-node
import sys
if sys.argv[1:]:
    sys.exit(print("found"))
sys.path[:0] = {[p for p in sys.path[1:] if p]!r}
from mcp.server.fastmcp import FastMCP
server = FastMCP("made-up")
def where() -> str:
    return "here"
server.tool()(where)
server.run()
""", encoding="utf-8")
    server.chmod(0o755)
    (data / "mcp_servers.json").write_text(
        '{"mcpServers": {"made-up": {"command": "made-up-server"}}}', encoding="utf-8")


def check_what_it_starts(app: App, folder: Path, data: Path) -> None:
    from websockets.sync.client import connect     # the backend has it as well

    token = next(line.partition("=")[2].strip(" \"'")
                 for line in (data / ".env").read_text(encoding="utf-8").splitlines()
                 if line.startswith("MANIFOLD_API_TOKEN="))
    asked = urllib.request.Request(f"{app.url}/harness/mcp-servers?refresh=true",
                                   headers={"Authorization": f"Bearer {token}"})
    servers = json.load(urllib.request.urlopen(asked, timeout=60))["servers"]
    ok([each["connected"] for each in servers] == [True],
       "an MCP server from npm starts, by its name alone", servers)

    said = ""
    with connect(f"ws{app.url.removeprefix('http')}/local/terminal?token={token}",
                 origin="http://localhost:3000") as terminal:
        # In two halves, so that what is typed is not taken for the answer.
        terminal.send(json.dumps({"type": "input", "data": (
            'echo "SAY""S $TERM $(locale charmap) $(pwd -P) $(made-up-server --here)."\n')}))
        end = time.monotonic() + 20
        while "SAYS" not in said or "." not in said.rpartition("SAYS")[2]:
            try:
                said += terminal.recv(timeout=max(0.1, end - time.monotonic()))
            except TimeoutError:
                break
    ok(f"SAYS xterm-256color UTF-8 {folder} found." in said,
       "the terminal knows what it is, opens at home and finds that program", said[-600:])


def check_an_update_of_the_app(folder: Path, env: dict, log: Path) -> None:
    """A coding agent's session stays open while the app is updated. The program
    reads its modules from its own file, and another one is there afterwards:
    every tool of such a session failed until it was reconnected (Phase 596)."""
    installed = folder / "installed"
    shutil.copytree(Path(PROGRAM[0]).parent, installed, symlinks=True)
    program = installed / Path(PROGRAM[0]).name
    bridge = Bridge(env, log, [str(program), *PROGRAM[1:]])
    limit = threading.Timer(60, bridge.process.kill)    # a broken one may never answer
    limit.start()
    try:
        size = program.stat().st_size
        program.unlink()
        program.write_bytes(bytes(size))
        said = bridge.instances()
        ok('"instances"' in said, "an agent's open session works on after an update", said)
        program.unlink()
        said = bridge.ask("tools/call", {"name": "get_skill", "arguments": {}})
        ok("Manifold" in said["content"][0]["text"] and not said.get("isError"),
           "and when the app was moved away", said)
    finally:
        limit.cancel()
        bridge.process.kill()
        bridge.process.wait(30)


def check(folder: Path) -> None:
    data, log = folder / "data", folder / "log.txt"
    data.mkdir()
    env = ({k: v for k, v in os.environ.items() if not k.startswith("MANIFOLD_")}
           if WINDOWS else as_from_finder())
    env |= {"HOME": str(folder), "USERPROFILE": str(folder), "APPDATA": str(folder),
            "MANIFOLD_DATA_DIR": str(data), "MANIFOLD_NO_BREADCRUMB": "1"}
    address = data / "running.json"

    other = http.server.ThreadingHTTPServer(("127.0.0.1", 8000), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    if not WINDOWS:
        install_from_npm(folder, data)
    bridge = Bridge(env, log)
    running: list[App] = []

    def start() -> App:
        running.append(App(env, log))
        return running[-1]
    try:
        said = bridge.instances()
        ok("another program answers there" in said, "an agent is told that the app is not running", said)
        begin = time.monotonic()
        app = start()
        ok(app.said.startswith("manifold: serving on ") and not app.url.endswith(":8000"),
           f"it starts beside another program, in {time.monotonic() - begin:.0f} s, on another port",
           app.said or log.read_text(errors="replace")[-2000:])
        if not app.said:
            return
        page = urllib.request.urlopen(app.url, timeout=20).read()
        ok(b"Manifold" in page, "the pages are in it", page[:200])
        check_version(app)
        said = bridge.instances()
        ok('"instances"' in said, "the agent finds it, with its token", said)
        if not WINDOWS:
            check_what_it_starts(app, folder, data)
            check_an_update_of_the_app(folder, env, log)
        again = start()
        ok(again.said == f"manifold: already serving on {app.url}" and again.process.wait(30) == 0,
           "opened twice, the second says where the first one is", again.said)
        app.process.kill()          # as a crash ends it
        app.process.wait(30)
        app = start()
        ok(app.said.startswith("manifold: serving on "), "after a crash it starts again", app.said)
        ended = app.quit()
        left = address.read_text() if address.exists() else None
        ok(ended == 0 and left == "", "it ends when the window is closed", (ended, left))
        ok(set(Other.asked) == {("/health", False)},
           "the other program never got the token", Other.asked)
        other.shutdown()
        other.server_close()
        app = start()
        said = bridge.instances()
        ok(app.url.endswith(":8000") and '"instances"' in said,
           "it is back on port 8000, and the agent finds it there", (app.said, said))
        ok(app.quit() == 0, "and ends")
    finally:
        for each in (*running, bridge):
            if each.process.poll() is None:
                each.process.kill()
                each.process.wait(30)


if __name__ == "__main__":
    # Windows may still hold a file for a moment after its program ended.
    with tempfile.TemporaryDirectory(prefix="manifold-packaged-",
                                     ignore_cleanup_errors=True) as made:
        check(Path(made).resolve())
    print(f"\n{len(failed)} check(s) failed" if failed else "\nall checks passed")
    sys.exit(1 if failed else 0)
