"""Phase 202: what an agent hears when the app is not running.

A refused connection is a restart, which is waited out, or an app that was
quit. Every call used to wait 42 seconds for the second as well, wait_for_launch
84, and the answer did not say how to start the app.
"""

import asyncio
import time

import httpx
import pytest

from app import mcp_server

PROGRAM = "/Applications/Manifold.app/Contents/Resources/backend/manifold-backend"


class Backend:
    """Refuses while `down`. Counts what was asked and how long was waited."""

    def __init__(self):
        self.down, self.asked, self.waited = True, 0, 0.0
        self.up_after = None               # seconds of waiting

    async def request(self, _method, path, **_options):
        self.asked += 1
        if self.up_after is not None and self.waited >= self.up_after:
            self.down = False
        if self.down:
            raise httpx.ConnectError("All connection attempts failed")
        if path == "/skill":
            return httpx.Response(200, text="# Playbook\n\n## Recipes\n")
        return httpx.Response(200, json={"instances": [], "settled": False})

    async def post(self, *_args, **_options):          # the audit row
        if self.down:
            raise httpx.ConnectError("All connection attempts failed")
        return httpx.Response(200, json={})

    async def get(self, *_args, **_options):           # /health
        raise httpx.ConnectError("not asked here")

    def stream(self, *_args, **_options):               # a file
        raise httpx.ConnectError("All connection attempts failed")

    async def took(self, call) -> tuple[float, object]:
        before = self.waited
        answer = await call
        return self.waited - before, answer


@pytest.fixture
def backend(monkeypatch):
    fake, real_sleep = Backend(), asyncio.sleep

    async def sleep(seconds):
        fake.waited += seconds
        await real_sleep(0)
    monkeypatch.setattr(mcp_server, "_client", fake)
    monkeypatch.setattr(mcp_server, "_app_answered", False)
    monkeypatch.setattr(mcp_server.asyncio, "sleep", sleep)
    return fake


async def test_an_app_that_never_answered_is_not_waited_for_long(backend):
    waited, answer = await backend.took(mcp_server.list_instances())
    assert waited == mcp_server.START_SECONDS
    assert answer["unreachable"] is True and "not running" in answer["error"]


async def test_a_restart_is_waited_out_once_and_then_it_is_not_running(backend):
    backend.down = False
    await mcp_server.list_instances()
    backend.down = True
    assert (await backend.took(mcp_server.list_instances()))[0] == mcp_server.RESTART_SECONDS
    assert (await backend.took(mcp_server.list_instances()))[0] == mcp_server.START_SECONDS
    backend.down = False                    # it is back: the next restart counts again
    assert "error" not in await mcp_server.list_instances()
    backend.down = True
    assert (await backend.took(mcp_server.list_instances()))[0] == mcp_server.RESTART_SECONDS


async def test_a_call_right_after_the_app_was_started_waits_for_it(backend):
    await mcp_server.list_instances()
    backend.up_after = backend.waited + 5
    assert "error" not in await mcp_server.list_instances()


async def test_the_playbook_waits_for_the_app_too(backend):
    backend.up_after = 5
    assert (await mcp_server.get_skill()).startswith("# Playbook")


async def test_a_wait_ends_when_the_app_is_not_running(backend, monkeypatch):
    """In Claude Code it may last 25 minutes."""
    monkeypatch.setattr(mcp_server, "_call_seconds", lambda: 1500.0)
    for answered, longest in ((False, mcp_server.START_SECONDS),
                              (True, mcp_server.RESTART_SECONDS)):
        mcp_server._app_answered = answered
        waited, launch = await backend.took(mcp_server.wait_for_launch("abc"))
        assert waited == longest
        assert launch["phase"] == "backend_not_running" and not launch["settled"]
        assert "The launch itself is not affected" in launch["phase_detail"]
        mcp_server._app_answered = answered
        waited, run = await backend.took(
            mcp_server.detached_status("i", "d00000000000", wait_seconds=1500))
        assert waited == longest and run["unreachable"] is True


async def test_no_wait_is_longer_than_was_asked_for(backend, monkeypatch):
    """Most clients end a call at 60 seconds, and this one took 84."""
    monkeypatch.undo()                                  # in real time
    monkeypatch.setattr(mcp_server, "_client", backend)
    monkeypatch.setattr(mcp_server, "_app_answered", True)
    began = time.monotonic()
    launch = await mcp_server.wait_for_launch("abc", timeout=1)
    assert time.monotonic() - began < 2.5
    # One second does not tell a restart from an app that was quit.
    assert launch["phase"] == "backend_restarting"


async def test_a_file_transfer_says_it_too(backend, tmp_path):
    (tmp_path / "a.txt").write_text("a")
    sent = await mcp_server.upload_file(
        str(tmp_path / "a.txt"), instance_id="i",
        remote_path="/workspace/ephemeral/a.txt")
    got = await mcp_server.download_file(
        "/workspace/ephemeral/a.txt", str(tmp_path / "b.txt"), instance_id="i")
    for answer in (sent, got):
        assert "Start the Manifold app" in answer["error"]
    assert not (tmp_path / "b.txt").exists()


def test_the_answer_says_how_to_start_this_app(monkeypatch):
    said = mcp_server._unreachable_hint(PROGRAM)
    assert 'open -g "/Applications/Manifold.app",' in said
    assert f'"{PROGRAM}" --doctor' in said
    # The app of this computer is not the one that a bridge elsewhere talks to.
    monkeypatch.setattr(mcp_server, "API_URL", "http://10.0.0.5:8000")
    assert "open" not in mcp_server._unreachable_hint(PROGRAM)
    monkeypatch.undo()
    for program in ("", r"C:\Manifold\backend\manifold-backend.exe"):
        said = mcp_server._unreachable_hint(program)
        assert "Start the Manifold app, then" in said and "open -g" not in said
