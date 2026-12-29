"""Phase 416: Ctrl-C in `manifold-agent`, with the real key signal.

asyncio.run gives the first Ctrl-C to the program as a cancellation, and not as
the KeyboardInterrupt that it waited for: it ended with a traceback, and the
session went on running (and writing files) without anybody watching. Its test
had raised the KeyboardInterrupt itself. Here the program is a real process that
talks to the real app over a real port."""

import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest
import uvicorn

from tests.harness_support import Reply, ScriptedModel, build_harness_app
from tests.test_client_left import until

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no SIGINT for one process")
BACKEND = Path(__file__).resolve().parents[1]


class Terminal:
    """The program, what it has written, and the keys."""

    def __init__(self, process):
        self.process, self.text = process, ""
        self.reading = asyncio.create_task(self._read())

    async def _read(self):
        while part := await self.process.stdout.read(4096):
            self.text += part.decode(errors="replace")

    def type(self, line: str) -> None:
        self.process.stdin.write(line.encode() + b"\n")

    def ctrl_c(self) -> None:
        self.process.send_signal(signal.SIGINT)


@pytest.fixture
async def start(tmp_path):
    """`await start(*arguments)`: the program beside an app whose model never
    finishes a reply. Gives the terminal and the app's sessions."""
    model = ScriptedModel([Reply(hang=True) for _ in range(4)])
    app = build_harness_app(tmp_path, model)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    running = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    open_: list[Terminal] = []

    async def go(*arguments: str) -> Terminal:
        terminal = Terminal(await asyncio.create_subprocess_exec(
            sys.executable, "-m", "app.agent_cli", "--api-url", f"http://127.0.0.1:{port}",
            "--no-workspace", "--model", "scripted", *arguments, cwd=BACKEND,
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "NO_COLOR": "1",
                 "PYTHONUNBUFFERED": "1"},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT))
        open_.append(terminal)
        terminal.sessions = lambda: app.state.harness.db.list_harness_sessions()
        return terminal

    yield go
    for terminal in open_:
        if terminal.process.returncode is None:
            terminal.process.kill()
        await terminal.process.wait()
        await terminal.reading
    server.should_exit = True
    await running


async def test_it_interrupts_the_turn_and_the_program_goes_on(start):
    terminal = await start()
    await until(lambda: "manifold> " in terminal.text)
    for turn in (1, 2):             # asyncio.run by itself handles only the first
        terminal.type("do something")
        await until(lambda: [s["status"] for s in terminal.sessions()] == ["running"])
        await asyncio.sleep(0.3)
        terminal.ctrl_c()
        await until(lambda: terminal.text.count("manifold> ") == turn + 1)
        [session] = terminal.sessions()
        assert (session["status"], session["status_reason"]) == ("paused", "interrupted_by_user")
    assert terminal.process.returncode is None and "Traceback" not in terminal.text
    terminal.ctrl_c()               # while it waits for a line: the end, at the first press
    assert await asyncio.wait_for(terminal.process.wait(), 5) == 0


async def test_a_prompt_from_the_command_line_ends_with_130(start):
    terminal = await start("-p", "do something")
    await until(lambda: [s["status"] for s in terminal.sessions()] == ["running"])
    await asyncio.sleep(0.3)
    terminal.ctrl_c()
    assert await asyncio.wait_for(terminal.process.wait(), 5) == 130
    [session] = terminal.sessions()
    assert (session["status"], session["status_reason"]) == ("paused", "interrupted_by_user")
    assert "Traceback" not in terminal.text
