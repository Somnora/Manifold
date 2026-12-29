"""Phase 422: the doctor and the watch, asked about real servers.

The doctor took every failed question for "refused" and called a backend that
hangs "not running, by design". The watch took any program on the port for
Manifold, and always looked at port 8000."""
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import address, doctor, liveness

MANIFOLD = json.dumps({"status": "ok", "mock": False})


@pytest.fixture
def serve():
    """`serve(status, body)`: the address of a real server that answers so.
    With body None it takes the question and says nothing."""
    servers, over = [], threading.Event()

    def start(status, body):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if body is None:
                    over.wait(20)
                    return
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    over.set()
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def nothing_of_this_computer(monkeypatch, tmp_path):
    for name in ("MANIFOLD_API_URL", "MANIFOLD_PORT", "MANIFOLD_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(liveness, "shell_running", lambda *a: False)
    monkeypatch.setattr(doctor, "shell_running", lambda *a: False)
    monkeypatch.setattr(doctor, "WEDGE_SECONDS", 0.3)


def first_line(url, tmp_path):
    lines, _ = doctor.diagnose(api_url=url, home=tmp_path, cwd=tmp_path, data_root=tmp_path)
    return lines[1]


def test_a_backend_that_hangs_is_not_called_gone(serve, tmp_path):
    url = serve(200, None)
    said = first_line(url, tmp_path)
    assert "no answer from" in said and "WEDGED" in said and "not running" not in said
    probe = liveness.probe_health(url, timeout=0.3)
    assert liveness.classify(probe, shell_alive=False) == liveness.WEDGED


@pytest.mark.parametrize("status, body", [
    (200, "<h1>Unreal</h1>"), (200, '{"status": "ok"}'), (200, "[]"), (404, "{}"), (500, "oops")])
def test_another_program_on_the_port_is_not_manifold(serve, tmp_path, status, body):
    seen = liveness.look(serve(status, body), tmp_path)
    assert seen.state == liveness.NOT_MANIFOLD
    assert "another program" in seen.detail and "answering at" not in seen.detail


def test_nor_is_one_that_hangs_up(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as server:
        def hang_up():
            for _ in range(2):
                server.accept()[0].close()
        threading.Thread(target=hang_up, daemon=True).start()
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        assert liveness.look(url, tmp_path).state == liveness.NOT_MANIFOLD
        assert "another program" in first_line(url, tmp_path)


def test_an_address_that_is_none_says_nothing_about_the_app(tmp_path):
    assert liveness.look("127.0.0.1:8000", tmp_path).state == liveness.UNKNOWN      # no http://


def test_the_watch_goes_where_the_app_says_it_answers(serve, tmp_path):
    lock = address.hold(tmp_path)
    try:
        for _ in range(2):              # and to the next place after a restart
            url = serve(200, MANIFOLD)
            address.say(lock, url)
            seen = liveness.look(None, tmp_path)
            assert (seen.state, seen.detail) == (liveness.UP, f"backend answering at {url}.")
    finally:
        lock.close()


def test_it_says_when_it_cannot_tell_what_is_running(tmp_path):
    (tmp_path / "manifold.db").write_bytes(b"this is no database, whatever its name says" * 40)
    assert liveness.count_live_launches(tmp_path / "manifold.db") is None
    assert "could not be read" in liveness.describe(liveness.APP_GONE, live_launches=None)
    assert "could not be read" not in liveness.describe(liveness.UP, live_launches=None)
    two = liveness.describe(liveness.NOT_MANIFOLD, live_launches=2)
    assert "2 instance(s)" in two and "Lambda" not in two       # there are other clouds


@pytest.mark.parametrize("given, code", [(["--help"], 0), (["--handshke"], 2)])
def test_the_doctor_knows_its_options(monkeypatch, capsys, given, code):
    def nothing(**kwargs):
        raise AssertionError("it began to check")
    monkeypatch.setattr(doctor, "diagnose", nothing)
    monkeypatch.setattr(sys, "argv", ["manifold-backend", "--doctor", *given])
    with pytest.raises(SystemExit) as end:
        doctor.main()
    assert end.value.code == code and "--no-handshake" in "".join(capsys.readouterr())
