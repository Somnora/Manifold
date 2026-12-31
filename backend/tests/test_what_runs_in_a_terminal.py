"""Closing a tab ends its shell with everything in it, so the page asks first
when something runs there (Phase 520). A real shell, like the other tests of
the local terminal; the one on a machine is the mock's."""

import os
import signal
import time

import pytest

from app import terminal_sessions
from app.terminal_sessions import TerminalSession
from tests.conftest import local_terminal
from tests.test_terminal import launch_connected, read_until


HERE = "http://127.0.0.1:8000/local"      # the address that local_terminal opens


def runs(client, where=HERE, session="s1") -> dict:
    answer = client.get(f"{where}/terminal/running", params={"session": session})
    assert answer.status_code == 200, answer.text
    return answer.json()


def until(client, wanted: dict) -> dict:
    return changes(lambda: runs(client), lambda said: said == wanted)


def changes(ask, enough) -> dict:
    end = time.monotonic() + 20
    while not enough(said := ask()) and time.monotonic() < end:
        time.sleep(0.05)
    return said


NOTHING = {"running": False, "program": None}


@pytest.mark.skipif(os.name == "nt", reason="POSIX pty only")
def test_a_shell_here_says_what_runs_in_front(client, monkeypatch):
    monkeypatch.setenv("SHELL", "/bin/sh")
    with local_terminal(client, "?session=s1") as ws:
        ws.send_json({"type": "input", "data": "echo rea''dy\r"})
        read_until(ws, "ready")
        assert until(client, NOTHING) == NOTHING
        ws.send_json({"type": "input", "data": "sleep 60\r"})
        sleeping = {"running": True, "program": "sleep"}
        assert until(client, sleeping) == sleeping
        ws.send_json({"type": "input", "data": "\x03"})
        assert until(client, NOTHING) == NOTHING
        ws.send_json({"type": "close"})
    assert runs(client) == NOTHING                      # there is no such shell


@pytest.mark.skipif(os.name == "nt", reason="POSIX pty only")
def test_ctrl_c_works_here_also_when_manifold_itself_ignores_it(client, monkeypatch):
    """Phase 620. `manifold-backend &` in a script: such a program is started with SIGINT
    ignored, and so was everything in its terminal."""
    monkeypatch.setenv("SHELL", "/bin/sh")
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with local_terminal(client, "?session=s1") as ws:
            ws.send_json({"type": "input", "data": "sh -c 'kill -INT $$; echo al''\"\"''ive'; echo en''ded\r"})
            assert "alive" not in read_until(ws, "ended")
            ws.send_json({"type": "close"})
    finally:
        signal.signal(signal.SIGINT, before)


def test_of_a_shell_on_a_machine_nobody_can_tell(client):
    machine = launch_connected(client)
    where = f"/instances/{machine}"
    with client.websocket_connect(f"{where}/terminal?session=s1") as ws:
        assert runs(client, where) == NOTHING           # nothing was entered yet
        ws.send_json({"type": "input", "data": "ls\r"})
        assert changes(lambda: runs(client, where), lambda said: said != NOTHING) == {
            "running": None, "program": None}
        ws.send_json({"type": "close"})


def test_the_terminal_here_is_nobodys_from_elsewhere(client):
    client._transport.client = ("192.0.2.7", 50000)
    assert client.get(f"{HERE}/terminal/running",
                      params={"session": "s1"}).status_code == 403


def shell(in_front) -> TerminalSession:
    return TerminalSession("local:t", write_input=lambda data: None,
                           resize=lambda cols, rows: None, close=lambda: None,
                           in_front=in_front)


def test_a_terminal_that_cannot_be_asked_is_not_called_empty():
    def broken():
        raise OSError("bad file")

    assert shell(broken).what_runs() == (None, None)


def test_a_program_without_a_name_still_runs(monkeypatch):
    monkeypatch.setattr(terminal_sessions, "_name_of", lambda pid: None)
    assert shell(lambda: 4242).what_runs() == (True, None)
