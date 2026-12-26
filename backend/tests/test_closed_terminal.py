"""A backend whose terminal window is closed (Phase 237).

The system sends SIGHUP then, which ends a program on the spot. The command an
agent was running went on with nobody watching it, and its session said
"running" until the next start.
"""

import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
PATIENCE_SECONDS = 60

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGHUP")


@pytest.fixture
def backend(tmp_path):
    """Starts a mock backend as `uv run uvicorn ...` does, once it answers."""
    started = []

    def start(*before: str) -> subprocess.Popen:
        log = tmp_path / "log"
        with log.open("wb") as out:
            process = subprocess.Popen(
                [*before, sys.executable, "-m", "uvicorn", "app.main:create_default_app",
                 "--factory", "--host", "127.0.0.1", "--port", "0"],
                cwd=BACKEND, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                env={"PATH": os.environ["PATH"], "HOME": str(tmp_path),
                     "MANIFOLD_DATA_DIR": str(tmp_path), "MANIFOLD_MOCK": "1",
                     "MANIFOLD_NO_BREADCRUMB": "1"})
        started.append(process)
        end = time.monotonic() + PATIENCE_SECONDS
        while not re.search(rb"Uvicorn running on", log.read_bytes()):
            assert process.poll() is None and time.monotonic() < end, log.read_text(
                encoding="utf-8")
            time.sleep(0.05)
        return process

    yield start
    for process in started:
        if process.poll() is None:
            process.kill()
        process.wait()


def _stops(folder: Path) -> list[str]:
    with sqlite3.connect(folder / "manifold-mock.db") as db:
        return [row[0] for row in db.execute(
            "SELECT detail FROM audit_log WHERE action = 'backend_stopped'")]


def test_it_stops_as_on_ctrl_c_and_says_why(backend, tmp_path):
    process = backend()
    process.send_signal(signal.SIGHUP)
    process.wait(PATIENCE_SECONDS)
    assert _stops(tmp_path) == ["its terminal was closed"]


def test_nohup_still_keeps_it_running(backend, tmp_path):
    process = backend("nohup")
    process.send_signal(signal.SIGHUP)
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(2)
    process.terminate()
    process.wait(PATIENCE_SECONDS)
    assert _stops(tmp_path) == ["lifespan shutdown"]


def test_an_answer_that_is_there_already_stays():
    """The demo has its own, and so may whoever runs us inside a program."""
    from fastapi import FastAPI

    from app.main import _stop_when_the_terminal_closes

    before = signal.getsignal(signal.SIGHUP)
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        _stop_when_the_terminal_closes(FastAPI())()
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        undo = _stop_when_the_terminal_closes(FastAPI())
        assert signal.getsignal(signal.SIGHUP) is not signal.SIG_DFL
        undo()
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)
