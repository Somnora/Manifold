"""The app when port 8000 is somebody else's (Phase 216).

It showed that program in its window and handed it the token. Real processes
and real ports here: desktop.py as the shell starts it, in mock mode.
"""

import http.server
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest

import desktop
from app import address, agent_cli, doctor, mcp_server

BACKEND = Path(desktop.__file__).parent
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX locks")


class _Program(http.server.BaseHTTPRequestHandler):
    """Answers everything with `page`, and keeps what it was sent."""
    page = b"<h1>Another program</h1>"

    def do_GET(self):
        self.server.got.append((self.path, self.headers.get("authorization")))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.page)
    do_POST = do_GET

    def log_message(self, *_):
        pass


class _Manifold(_Program):
    page = b'{"status": "ok", "mock": false, "version": "0", "instances": []}'


@pytest.fixture
def program():
    """program(kind) starts one on a free port."""
    running = []

    def start(kind=_Program, port=0):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), kind)
        server.got = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append(server)
        return server
    yield start
    for server in running:
        server.shutdown()
        server.server_close()


def test_the_first_port_that_nobody_uses(program):
    taken = program().server_port
    everywhere = socket.create_server(("", 0))      # on every address, as Unreal has it
    free = socket.create_server(("127.0.0.1", 0))
    ports = [taken, everywhere.getsockname()[1], free.getsockname()[1]]
    free.close()
    with everywhere, address.take_port(ports) as ours:
        assert ours.getsockname() == ("127.0.0.1", ports[2])
        with pytest.raises(OSError, match="is in use"):
            address.take_port(ports[:2])
    assert not address.is_manifold(taken)
    assert address.is_manifold(program(_Manifold).server_port)


def test_one_backend_for_a_data_folder(tmp_path, program, monkeypatch):
    monkeypatch.delenv("MANIFOLD_MOCK", raising=False)
    lock = address.hold(tmp_path)
    assert lock and address.hold(tmp_path) is None and address.written(tmp_path) == {}
    url = f"http://127.0.0.1:{program(_Manifold).server_port}"
    address.say(lock, url)
    assert address.written(tmp_path) == {"url": url, "pid": os.getpid()}
    assert address.hold_or_find(tmp_path) == (None, url)

    # Mock mode has its own database, and nobody is sent there by mistake.
    monkeypatch.setenv("MANIFOLD_MOCK", "1")
    assert address.written(tmp_path) == {}
    address.hold(tmp_path).close()
    monkeypatch.delenv("MANIFOLD_MOCK")

    # One that holds the folder and does not answer is named, not joined.
    address.say(lock, f"http://127.0.0.1:{program().server_port}")
    with pytest.raises(TimeoutError, match=rf"process {os.getpid()}\) and does not answer"):
        address.hold_or_find(tmp_path, patience=0.3)
    # One that stops is taken over from.
    threading.Timer(0.3, lock.close).start()
    again, there = address.hold_or_find(tmp_path)
    assert again and there == "" and address.written(tmp_path) == {}
    again.close()


@pytest.mark.parametrize("text", ["", "{", "[]", '{"url": 5}', '{"pid": 1}'])
def test_a_broken_file_is_no_address(tmp_path, text):
    (tmp_path / "running.json").write_text(text)
    assert address.written(tmp_path) == {}


def _start(data, **env):
    """desktop.py as the shell starts it, and the line it says where it is on."""
    process = subprocess.Popen(
        [sys.executable, "-c",
         # The usual ports may be in use on the computer that runs this.
         f"import sys; from app import address; address.PORTS = {env.pop('ports')}; "
         f"address.USUAL_PORT = address.PORTS[0]; import desktop; desktop.main()"],
        cwd=BACKEND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, env={
            **{k: v for k, v in os.environ.items() if k != "MANIFOLD_PORT"},
            "MANIFOLD_MOCK": "1", "MANIFOLD_NO_BREADCRUMB": "1",
            "MANIFOLD_DATA_DIR": str(data), "MANIFOLD_PARENT_WATCHDOG": "1", **env})
    return process, process.stdout.readline().strip()


def test_the_app_beside_another_program(tmp_path, program, monkeypatch):
    other = program()
    free, more = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
    ports = [other.server_port, free.getsockname()[1], more.getsockname()[1]]
    free.close()
    more.close()
    url = f"http://127.0.0.1:{ports[1]}"
    first, said = _start(tmp_path, ports=ports)
    try:
        assert said == f"manifold: serving on {url}"
        monkeypatch.setenv("MANIFOLD_MOCK", "1")
        assert address.written(tmp_path) == {"url": url, "pid": first.pid}
        [told] = [n for n in httpx.get(f"{url}/notifications").json()["notifications"]
                  if n["kind"] == "other_port"]
        assert str(ports[1]) in told["title"] and "localhost:8000" in told["body"]
        assert httpx.get(f"{url}/settings/status").json()["agent_command"].endswith(url)
        assert {path for path, _ in other.got} <= {"/health"}

        # Opened again: it says where the first one is, and ends.
        second, said = _start(tmp_path, ports=ports)
        assert said == f"manifold: already serving on {url}" and second.wait(20) == 0
        second.stdin.close()
        second.stdout.close()
        # A backend of another folder on the usual port is opened, as ever.
        third, said = _start(tmp_path / "other", ports=ports[1:])
        assert said == f"manifold: already serving on {url}" and third.wait(20) == 0
        third.stdin.close()
        third.stdout.close()
        assert not (tmp_path / "other" / "manifold-mock.db").exists()
    finally:
        first.stdin.write("q")
        first.stdin.close()
        first.wait(30)
        first.stdout.close()
    assert address.written(tmp_path) == {}


def test_a_chosen_port_that_is_taken_is_said(tmp_path, program):
    port = program().server_port
    ended = subprocess.run(
        [sys.executable, "desktop.py"], cwd=BACKEND, capture_output=True, text=True,
        timeout=60, stdin=subprocess.DEVNULL, env={
            **os.environ, "MANIFOLD_MOCK": "1", "MANIFOLD_NO_BREADCRUMB": "1",
            "MANIFOLD_DATA_DIR": str(tmp_path), "MANIFOLD_PORT": str(port)})
    assert ended.returncode == 1
    assert ended.stderr.strip() == f"manifold: port {port} is in use"


# -- the programs that look for the app ----------------------------------------


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.setattr(mcp_server, "_client", None)
    monkeypatch.setattr(mcp_server, "API_TOKEN", "the-token")
    monkeypatch.setattr(mcp_server, "API_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(mcp_server, "_drift_note", None)        # put back after
    monkeypatch.setattr(mcp_server, "_drift_asked", 0.0)
    monkeypatch.setattr(mcp_server, "START_SECONDS", 0.0)
    monkeypatch.setattr(mcp_server, "RESTART_SECONDS", 0.0)


async def test_the_bridge_follows_the_app_and_tells_nobody_else(program, bridge, monkeypatch):
    app, other, moved = program(_Manifold), program(), program(_Manifold)
    now = {"server": app, "token": ""}          # it never ran: no token yet
    monkeypatch.setattr(mcp_server, "the_app", lambda: (
        f"http://127.0.0.1:{now['server'].server_port}", now["token"]))
    assert (await mcp_server.list_instances())["instances"] == []
    assert app.got[0] == ("/health", None) and ("/instances", None) in app.got
    now["token"] = "the-token"
    await mcp_server.list_instances()
    assert ("/instances", "Bearer the-token") in app.got

    now["server"] = other
    answer = await mcp_server.list_instances()
    assert answer["unreachable"] and "another program answers there" in answer["error"]
    assert other.got and set(other.got) == {("/health", None)}

    now["server"] = moved
    assert (await mcp_server.list_instances())["instances"] == []


async def test_the_bridge_asks_again_after_a_quiet_while(program, bridge, monkeypatch):
    app = program(_Manifold)
    monkeypatch.setattr(mcp_server, "API_URL", f"http://127.0.0.1:{app.server_port}")
    await mcp_server.list_instances()
    await mcp_server.list_instances()
    before = app.got.count(("/health", None))
    port = app.server_port
    app.shutdown()
    app.server_close()
    other = program(port=port)
    monkeypatch.setattr(mcp_server._TokenForManifold, "QUIET_SECONDS", 0.0)
    assert "error" in await mcp_server.list_instances()
    assert before == 1 and set(other.got) == {("/health", None)}


async def test_the_terminal_agent_keeps_the_token_too(program):
    other, app = program(), program(_Manifold)
    for server in (other, app):
        cli = agent_cli.AgentCLI(api_url=f"http://127.0.0.1:{server.server_port}",
                                 token="the-token")
        try:
            if server is app:
                assert (await cli._req("GET", "/instances"))["instances"] == []
            else:
                with pytest.raises(agent_cli.CliHttpError, match="another program answers"):
                    await cli._req("GET", "/instances")
        finally:
            await cli.aclose()
    assert other.got == [("/health", None)]
    assert app.got == [("/health", None), ("/instances", "Bearer the-token")]


def test_the_doctor_looks_where_the_app_is(tmp_path, program, monkeypatch):
    for name in ("MANIFOLD_API_URL", "MANIFOLD_PORT", "MANIFOLD_MOCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(doctor, "DATA_ROOT", tmp_path)
    assert doctor.default_api_url() == "http://127.0.0.1:8000"
    other = program()
    url = f"http://127.0.0.1:{other.server_port}"
    (tmp_path / "running.json").write_text(json.dumps({"url": url, "pid": 1}))
    assert doctor.default_api_url() == url
    lines, good = doctor.diagnose(home=tmp_path, cwd=tmp_path, data_root=tmp_path)
    assert not good and "it is not Manifold" in "\n".join(lines)
    assert set(other.got) == {("/health", None)}
