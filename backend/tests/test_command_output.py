"""What a command prints, over a real SSH connection that the app itself opened
(tests/ssh_box.py; every other test hands the connection in)."""

import asyncio
from dataclasses import replace

import asyncssh
import pytest

from app.connections import ManagedConnection
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import Box
from tests.test_connection import SSH


@pytest.fixture
async def box(tmp_path):
    async with Box(tmp_path / "box") as box:
        yield box


@pytest.fixture
async def conn(box, tmp_path):
    key = tmp_path / "id"
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(key))
    conn = ManagedConnection("127.0.0.1", replace(SSH, private_key_path=str(key)),
                             port=box.port)
    conn.start()
    async with asyncio.timeout(PATIENCE_SECONDS):
        while conn.ssh_connection() is None:
            await asyncio.sleep(0.01)
    yield conn
    await conn.close()


@pytest.mark.parametrize("printed, read", [
    (b"loss 0.1 \xff\nnext\n", "loss 0.1 \ufffd\nnext\n"),
    (b"\x96\x88 half a character first and last \xc3",
     "\ufffd\ufffd half a character first and last "),
    (bytes(range(128, 256)) * 300, "\ufffd" * 128 * 300),
], ids=["one byte", "half a character", "a binary file"])
async def test_bytes_that_are_not_text_do_not_cut_the_connection(
        box, conn, printed, read):
    """They did: the command answered with nothing, not even an exit code,
    and every job, terminal and upload on the box broke off with it."""
    link = conn.ssh_connection()
    other = asyncio.create_task(conn.run("sleep forever"))
    terminal = await link.create_process(term_type="xterm-256color")
    box.says["cat it"] = printed

    assert await conn.run("cat it") == (0, read, "")
    job = await link.create_process("cat it")           # how a job is followed
    assert await job.stdout.read() == read

    assert conn.ssh_connection() is link and not link.is_closed()
    assert not other.done()
    other.cancel()
    terminal.close()


async def test_a_command_whose_link_went_down_has_no_result(box, conn):
    """It came back as an empty answer with the exit code None."""
    running = asyncio.create_task(conn.run("sleep forever"))
    async with asyncio.timeout(PATIENCE_SECONDS):
        while not box.links:
            await asyncio.sleep(0.01)
    await conn.run("true")                               # it has begun by now
    box.break_links()
    with pytest.raises(ConnectionError, match="its result is unknown"):
        await running
