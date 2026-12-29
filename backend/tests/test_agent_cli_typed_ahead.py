"""Phase 420: a line that was typed or pasted before an approval card was on the
screen answered it, and the command ran. The program is a real process in a real
terminal here, because a pipe has no such line waiting."""
import asyncio
import os
import sys
from pathlib import Path

import pytest
import uvicorn

from app.agent_cli import drop_typed_ahead
from tests.harness_support import (Reply, ScriptedModel, build_harness_app, call,
                                   make_git_repo)
from tests.test_client_left import until

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no such terminal")
BACKEND = Path(__file__).resolve().parents[1]
TOKEN = "t" * 40


@pytest.fixture
async def terminal(tmp_path):
    """What is on the screen (`terminal.text`), and `terminal.type(line)`."""
    repo = make_git_repo(tmp_path / "work" / "repo")
    asks = [Reply(tool_calls=[call("run_shell", {"command": f"touch {name}"})])
            for name in ("one.txt", "two.txt")]
    app = build_harness_app(tmp_path, ScriptedModel([*asks, Reply(content="All done.")]),
                            api_token=TOKEN)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    running = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    ours, its = os.openpty()
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "app.agent_cli", "--api-url", f"http://127.0.0.1:{port}",
        "--workspace-root", str(repo), "--model", "scripted", cwd=BACKEND,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "TERM": "xterm",
             "NO_COLOR": "1", "MANIFOLD_API_TOKEN": TOKEN},
        stdin=its, stdout=its, stderr=its)
    os.close(its)

    class Terminal:
        text = ""

        def read(self):
            try:
                self.text += os.read(ours, 65536).decode(errors="replace")
            except OSError:                 # the program has ended
                loop.remove_reader(ours)

        def type(self, line):
            os.write(ours, line.encode() + b"\n")

    screen, loop = Terminal(), asyncio.get_running_loop()
    screen.repo = repo
    loop.add_reader(ours, screen.read)
    yield screen
    if process.returncode is None:
        process.kill()
    await process.wait()
    loop.remove_reader(ours)
    os.close(ours)
    server.should_exit = True
    await running


async def test_an_answer_that_came_before_its_question_is_none(terminal):
    dropped = "typed before this question"
    await until(lambda: "manifold> " in terminal.text)
    terminal.type("please go on\na")               # pasted: the second line is an "a"
    await until(lambda: "[v]iew full: " in terminal.text)
    await asyncio.sleep(0.5)
    assert dropped in terminal.text and "approved (" not in terminal.text
    assert not (terminal.repo / "one.txt").exists()

    terminal.type("a\na")                          # pressed twice
    await until(lambda: terminal.text.count(dropped) == 2)
    assert (terminal.repo / "one.txt").exists()
    await asyncio.sleep(0.5)
    assert not (terminal.repo / "two.txt").exists()

    terminal.type("d")
    await until(lambda: "All done." in terminal.text)
    assert "denied (" in terminal.text and not (terminal.repo / "two.txt").exists()


def test_what_a_program_sends_through_a_pipe_is_read(monkeypatch):
    ours, its = os.pipe()
    os.write(its, b"y\n")
    with os.fdopen(ours) as source:
        monkeypatch.setattr(sys, "stdin", source)
        assert drop_typed_ahead() is False and source.readline() == "y\n"
    os.close(its)
