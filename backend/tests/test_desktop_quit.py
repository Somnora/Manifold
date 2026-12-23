"""Quitting the app stops what it started, and the log says so (Phase 132).

Real processes and real pipes: desktop.py runs as the app runs it, in mock
mode with its own data folder, with a stand-in for llama-server.
"""

import asyncio
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request
from contextlib import closing
from pathlib import Path

import httpx
import pytest

import desktop
from app.harness.tools import manifold_ops
from app.sidecar_client import SidecarError
from harness_support import PATIENCE_SECONDS
from test_harness_r5_http import launch_active

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and signals")

BACKEND = Path(desktop.__file__).parent

LLAMA_SERVER = f"""#!{sys.executable}
import http.server, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.HTTPServer(("127.0.0.1", port),
                       http.server.SimpleHTTPRequestHandler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _until(what, check):
    end = time.monotonic() + PATIENCE_SECONDS
    while time.monotonic() < end:
        try:
            found = check()
        except OSError:
            found = None
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError(f"waited {PATIENCE_SECONDS:.0f} s for {what}")


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


class App:
    """desktop.py as the native shell runs it."""

    def __init__(self, folder: Path):
        self.data = folder / "data"
        (self.data / "models").mkdir(parents=True)
        (self.data / "models" / "tiny.gguf").write_bytes(b"GGUF")
        tools = folder / "bin"
        tools.mkdir()
        (tools / "llama-server").write_text(LLAMA_SERVER)
        (tools / "llama-server").chmod(0o755)
        self.port = _free_port()
        self.env = {
            **os.environ, "PATH": f"{tools}:{os.environ['PATH']}",
            "MANIFOLD_MOCK": "1", "MANIFOLD_NO_BREADCRUMB": "1",
            "MANIFOLD_DATA_DIR": str(self.data), "MANIFOLD_PORT": str(self.port),
            "MANIFOLD_PARENT_WATCHDOG": "1"}
        self.process = None
        self.model_server = None        # its pid

    def start(self):
        self.process = subprocess.Popen(
            [sys.executable, "desktop.py"], cwd=BACKEND, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def call(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            None if body is None else json.dumps(body).encode(),
            {"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.load(answer)

    def markers(self) -> list[tuple[str, str]]:
        with closing(sqlite3.connect(self.data / "manifold-mock.db")) as conn:
            return conn.execute(
                "SELECT action, detail FROM audit_log WHERE action LIKE 'backend_%' "
                "ORDER BY id").fetchall()


@pytest.fixture
def app(tmp_path):
    app = App(tmp_path)
    yield app
    if app.process is not None:
        app.process.kill()
        app.process.wait()
    if app.model_server and not _gone(app.model_server):
        os.kill(app.model_server, signal.SIGKILL)     # the test failed


def _quit(process):
    process.stdin.write(b"q")
    process.stdin.flush()


def _vanish(process):
    # A shell that dies closes both ends at once: our stdin reports it, and
    # our stdout has nobody left to read it.
    process.stdout.close()
    process.stdin.close()


@pytest.mark.parametrize("end, reason", [
    (_quit, "the app was quit"),
    (_vanish, "the app went away without quitting"),
])
def test_quitting_stops_what_the_app_started(app, end, reason):
    """A model server holds gigabytes. The quit used to end the backend by
    force, so the server ran on with nothing left that knew about it, and
    the next start reported a crash."""
    app.start()
    _until("the backend", lambda: app.call("/health"))
    server = app.call("/local-runners/start", {
        "engine": "llamacpp", "model": "tiny.gguf", "port": _free_port()})["runner"]
    app.model_server = server["pid"]
    _until("the model server", lambda: urllib.request.urlopen(
        f"http://127.0.0.1:{server['port']}/", timeout=5).status == 200)

    end(app.process)

    assert app.process.wait(PATIENCE_SECONDS) == 0
    assert _gone(app.model_server)
    markers = app.markers()
    assert [action for action, _ in markers] == ["backend_started", "backend_stopped"]
    assert markers[-1][1] == reason
    # In mock mode the record used to go into a second, empty database.
    assert not (app.data / "manifold.db").exists()


def test_quitting_while_it_still_starts(app):
    app.start()
    _quit(app.process)
    assert app.process.wait(PATIENCE_SECONDS) == 0
    assert app.markers()[-1] == ("backend_stopped", "the app was quit")


def test_a_run_ended_by_force_is_reported_at_the_next_start(app):
    app.start()
    _until("the backend", lambda: app.call("/health"))
    app.process.send_signal(signal.SIGKILL)
    app.process.wait()

    app.start()
    _until("the backend", lambda: app.call("/health"))
    _quit(app.process)
    assert app.process.wait(PATIENCE_SECONDS) == 0
    assert [action for action, _ in app.markers()] == [
        "backend_started", "backend_died_unrecorded",
        "backend_started", "backend_stopped"]


def _script(tmp_path, code: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "manifold.db")], cwd=BACKEND,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def test_a_stop_that_hangs_is_cut_off(tmp_path):
    """A backend that lives on holds the port, and the next launch of the app
    would attach to it. It goes, takes the model servers along, and says so."""
    with closing(sqlite3.connect(tmp_path / "manifold.db")) as conn:
        conn.execute("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, at TEXT, "
                     "actor TEXT, action TEXT, detail TEXT)")
    process = _script(tmp_path, """
import sys, time, types, desktop
desktop.REACT_SECONDS = 0.3
settings = types.SimpleNamespace(db_path=sys.argv[1])
runners = types.SimpleNamespace(kill_all=lambda: print("model servers ended", flush=True))
app = types.SimpleNamespace(state=types.SimpleNamespace(settings=settings, local_runners=runners))
desktop._watch_parent({"app": app, "server": types.SimpleNamespace()})
print("ready", flush=True)
time.sleep(600)
""")
    try:
        assert process.stdout.readline() == "ready\n"
        process.stdin.close()
        assert process.wait(PATIENCE_SECONDS) == 1
        assert process.stdout.read() == "model servers ended\n"
    finally:
        process.kill()
        process.wait()
        process.stdout.close()
    with closing(sqlite3.connect(tmp_path / "manifold.db")) as conn:
        assert conn.execute("SELECT action, detail FROM audit_log").fetchall() == [
            ("backend_stopped",
             "the app went away without quitting; clean-up cut off after 0 s")]


def test_no_child_process_can_take_the_quit(tmp_path):
    """A child started without a stdin of its own inherits ours. One that
    reads it would have swallowed the byte, and the app would wait in vain."""
    process = _script(tmp_path, """
import subprocess, sys, time, desktop
desktop.REACT_SECONDS = 0
desktop._watch_parent({})
child = "import sys; print('child read', repr(sys.stdin.read()))"
subprocess.run([sys.executable, "-c", child], timeout=30)
time.sleep(600)
""")
    try:
        assert process.stdout.readline() == "child read ''\n"
        process.stdin.write("q")
        process.stdin.flush()
        assert process.wait(PATIENCE_SECONDS) == 1
    finally:
        process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


# -- a GPU shutdown asked for just before the quit -----------------------------


@pytest.mark.parametrize("verb, path, work", [
    ("DELETE", "/instances/i-1", "terminate"),
    ("POST", "/clusters/c-1/terminate", "terminate_cluster"),
])
async def test_a_gpu_shutdown_outlives_its_request(client, monkeypatch, verb, path, work):
    """The quit ends open requests after a second. Pressing Terminate and then
    quitting used to leave the instance running, and billing."""
    entered, release, finished = asyncio.Event(), asyncio.Event(), []

    async def slow(*args, **kwargs):
        entered.set()
        await release.wait()
        finished.append(work)
        return {}

    monkeypatch.setattr(client.app.state.orchestrator, work, slow)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(client.app),
                                 base_url="http://test") as http:
        request = asyncio.create_task(http.request(verb, path))
        await asyncio.wait_for(entered.wait(), PATIENCE_SECONDS)
        request.cancel()                    # what uvicorn does to it
        with pytest.raises(asyncio.CancelledError):
            await request
    release.set()
    assert await manifold_ops.finish_in_flight(PATIENCE_SECONDS) == 0
    assert finished == [work]


def test_a_quit_never_turns_a_rescue_into_a_deletion(client, mock_client, monkeypatch):
    """An instance nobody can reach is terminated without saving its files. A
    quit closes the connections, which looks the same to a termination that
    is still asking what there is to save. So it is stopped before that."""
    monkeypatch.setattr("app.main.HARNESS_OPS_SHUTDOWN_WAIT_SECONDS", 0.05)
    orchestrator = client.app.state.orchestrator
    _, instance_id = launch_active(client)
    asking, closing = asyncio.Event(), asyncio.Event()

    class Sidecar:
        async def unpersisted_files(self):
            asking.set()
            await closing.wait()
            raise SidecarError("connection closed")

    monkeypatch.setattr(orchestrator, "sidecar_for", lambda _id: Sidecar())
    close_connections = orchestrator.shutdown

    async def shutdown():
        closing.set()
        await asyncio.sleep(0.1)            # time enough to carry on
        await close_connections()

    monkeypatch.setattr(orchestrator, "shutdown", shutdown)
    client.portal.start_task_soon(
        manifold_ops.finish_if_cancelled, orchestrator.terminate(instance_id))
    client.portal.call(asking.wait)
    client.__exit__()                       # the backend stops
    assert mock_client.instances[instance_id].status == "active"
