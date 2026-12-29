"""`manifold-agent` in a real terminal, because a pipe has no line waiting, no
arrow keys and no longest line.

Phase 420: a line that was typed or pasted before an approval card was on the
screen answered it, and the command ran.
Phase 421: each line of a pasted text was a message of its own."""
import asyncio
import os
import signal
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
    model = ScriptedModel([*asks, Reply(content="All done.")])
    app = build_harness_app(tmp_path, model, api_token=TOKEN)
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
        stdin=its, stdout=its, stderr=its,
        start_new_session=True)     # the line editor sends a Ctrl-C to its whole group, us included
    os.close(its)

    class Terminal:
        text = ""

        def read(self):
            try:
                self.text += os.read(ours, 65536).decode(errors="replace")
            except OSError:                 # the program has ended
                loop.remove_reader(ours)

        def type(self, line, enter="\n"):
            os.write(ours, (line + enter).encode())

        def ctrl_c(self):
            process.send_signal(signal.SIGINT)

    screen, loop = Terminal(), asyncio.get_running_loop()
    screen.repo = repo
    screen.sent = lambda: [
        t["content"] for s in app.state.harness.db.list_harness_sessions()
        for t in app.state.harness.db.list_harness_turns(s["id"]) if t["role"] == "user"]
    screen.model = model
    loop.add_reader(ours, screen.read)
    yield screen
    if process.returncode is None:
        process.kill()
    await process.wait()
    loop.remove_reader(ours)
    os.close(ours)
    server.should_exit = True
    await running


async def prompt_number(terminal, count):
    await until(lambda: terminal.text.count("manifold> ") >= count)
    await asyncio.sleep(0.2)            # its own look for the rest of a paste


async def test_an_answer_that_came_before_its_question_is_none(terminal):
    dropped = "typed before this question"
    terminal.model.replies[0].wait_for = typed = asyncio.Event()
    await prompt_number(terminal, 1)
    terminal.type("please go on")
    await until(terminal.sent)
    terminal.type("a")                              # while the model is still working
    await asyncio.sleep(0.1)
    typed.set()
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


async def test_a_pasted_text_is_one_message(terminal):
    terminal.model.replies.clear()
    terminal.model.push(*(Reply(content=f"Answer {n}.") for n in range(4)))
    await prompt_number(terminal, 1)
    terminal.type("Why is this?\nTraceback:\n  File x.py\nValueError: äöü", enter="")
    await until(lambda: "4 lines pasted" in terminal.text)
    assert terminal.sent() == []        # nothing goes out before Enter
    terminal.type("\n")                 # pressed twice: still one message
    await until(lambda: "Answer 0." in terminal.text)
    assert terminal.sent() == ["Why is this?\nTraceback:\n  File x.py\nValueError: äöü"]

    await prompt_number(terminal, 2)
    terminal.type("wrong\nclipboard")
    await until(lambda: "2 lines pasted" in terminal.text)
    await asyncio.sleep(0.2)
    terminal.ctrl_c()                   # drops it, and the program stays
    await prompt_number(terminal, 3)
    assert len(terminal.sent()) == 1


async def test_a_line_can_be_edited_repeated_and_long(terminal):
    terminal.model.replies.clear()
    terminal.model.push(*(Reply(content=f"Answer {n}.") for n in range(4)))
    left, up = "\x1b[D", "\x1b[A"
    await prompt_number(terminal, 1)
    terminal.type(f"helo{left}l")
    await until(lambda: "Answer 0." in terminal.text)
    await prompt_number(terminal, 2)
    terminal.type(f"{up} again")
    await until(lambda: "Answer 1." in terminal.text)
    await prompt_number(terminal, 3)
    long = "word " * 700 + "end"
    for at in range(0, len(long), 400):
        terminal.type(long[at:at + 400], enter="")
        await asyncio.sleep(0.02)
    terminal.type("")
    await until(lambda: "Answer 2." in terminal.text)
    assert terminal.sent() == ["hello", "hello again", long]
