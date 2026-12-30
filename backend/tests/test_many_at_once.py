"""A machine's sshd takes ten commands, transfers and terminals at the same time
over one connection and turns the next one away (Phase 471). Here is a real SSH
server that does the same (`max_sessions` in tests/ssh_box.py)."""

import asyncio
import os
import time
from types import SimpleNamespace

import asyncssh
import pytest

import app.connections as connections
import app.mcp_server as mcp_server
from app import folder_download, uploads
from app.harness.workspace import SshExecutor, WorkspaceUnavailable
from tests.ssh_box import VOLUME
from tests.test_uploads import backend, box, conn, pieces, sha256, until  # noqa: F401


@pytest.fixture
async def full(box, conn):  # noqa: F811
    """Every place on the machine is taken, until this is called."""
    box.max_sessions = 3
    ssh = conn.ssh_connection()
    open_ones = [await ssh.create_process("sleep forever") for _ in range(3)]

    def ends():
        open_ones.pop().close()

    yield ends
    while open_ones:
        ends()


async def test_sixteen_files_at_once_all_arrive(box, backend, tmp_path):  # noqa: F811
    """An agent did about that on 2026-12-29, and eleven uploads were refused."""
    box.max_sessions = 10
    files = {f"part-{n}.py": os.urandom(200_000 + n) for n in range(16)}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)

    said = await asyncio.gather(*(
        mcp_server.upload_file(str(tmp_path / name), "code/") for name in files))

    assert [answer.get("complete") for answer in said] == [True] * 16, said
    for name, data in files.items():
        assert box.path(f"{VOLUME}/code/{name}").read_bytes() == data
    assert box.turned_away                      # so the limit was really met


async def test_uploads_do_not_wait_for_each_other_for_good(box, conn):  # noqa: F811
    """Each one takes a single place. With the transfer kept open during the
    checksum, as many uploads as there are places never ended."""
    box.max_sessions = 3
    here = asyncio.Barrier(3)                   # all three hold their transfer

    async def chunks(data):
        await here.wait()
        async for piece in pieces(data):
            yield piece

    async def one(n):
        data = os.urandom(50_000)
        return await uploads.receive(conn, f"{VOLUME}/{n}.bin", chunks(data),
                                     total=len(data), sha256=sha256(data))

    began = time.monotonic()
    done = await asyncio.gather(*(one(n) for n in range(3)))
    assert [answer["complete"] for answer in done] == [True] * 3
    assert time.monotonic() - began < connections.ROOM_SECONDS / 2


async def test_uploads_share_one_place(box, conn):  # noqa: F811
    """Twelve large ones, and there is room for commands all the while."""
    box.max_sessions = 3
    here = asyncio.Barrier(13)

    async def one(n):
        async def chunks():
            yield b"first"
            await here.wait()
            yield b"last"
        return await uploads.receive(conn, f"{VOLUME}/{n}.bin", chunks())

    running = [asyncio.create_task(one(n)) for n in range(12)]
    await until(lambda: here.n_waiting == 12)
    assert await conn.run("true") == (0, "", "")
    assert box.turned_away == 0
    await here.wait()
    assert [answer["bytes"] for answer in await asyncio.gather(*running)] == [9] * 12


async def test_a_small_file_is_not_behind_all_of_the_large_ones():
    """Each large one has 8 MB ready to go: 64 pieces."""
    sent = []

    class File:
        def __init__(self, name):
            self.name = name

        async def write(self, piece, at):
            sent.append(self.name)
            await asyncio.sleep(0.001)

    machine = SimpleNamespace(writes=connections.WriteTurns())
    large = [asyncio.create_task(uploads._write_block(
        machine, File("large"), bytes(uploads.WRITE_BYTES), 0)) for _ in range(6)]
    await until(lambda: len(sent) > 50)
    before = len(sent)
    await uploads._write_block(machine, File("small"), b"small", 0)
    # Behind one piece of each, and what had its turn already; not behind the
    # 330 that are left.
    assert sent.index("small") - before <= len(large) + machine.writes.MOST
    await asyncio.gather(*large)
    assert sent.count("large") == 6 * 64


async def test_who_gives_up_does_not_end_the_others_upload(box, conn):  # noqa: F811
    go_on = asyncio.Event()

    async def chunks():
        yield b"a" * 1000
        await go_on.wait()
        yield b"b"

    stays, leaves = (asyncio.create_task(uploads.receive(
        conn, f"{VOLUME}/{name}", chunks())) for name in ("stays", "leaves"))
    await until(lambda: len(conn.uploading) == 2 and conn._shared_sftp.users == 2)
    leaves.cancel()
    await asyncio.wait({leaves})
    go_on.set()
    assert (await stays)["bytes"] == 1001
    assert conn._shared_sftp is None                    # and the place is free


async def test_after_a_break_the_next_upload_has_a_new_session(box, conn):  # noqa: F811
    async def endless():
        while True:
            yield bytes(100_000)
            await asyncio.sleep(0.01)

    broken = [asyncio.create_task(uploads.receive(
        conn, f"{VOLUME}/{n}", endless())) for n in range(3)]
    await until(lambda: conn._shared_sftp and conn._shared_sftp.users == 3)
    box.break_links()
    for task in broken:
        with pytest.raises(ConnectionError):
            await task
    await until(lambda: conn.ssh_connection() is not None)
    assert (await uploads.receive(conn, f"{VOLUME}/0", pieces(b"new")))["bytes"] == 3


async def test_what_is_on_the_way_follows_the_line(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(connections.time, "monotonic", lambda: now[0])
    turns = connections.WriteTurns()

    async def answered_after(seconds: float) -> None:
        end = asyncio.Event()
        # As many as there are places: none may be lost, nor one too many given.
        sent = [await turns.send(end.wait) for _ in range(turns.at_once)]
        assert turns._free.locked()
        now[0] += seconds
        end.set()
        await asyncio.wait(sent)
        await asyncio.sleep(0)

    for _ in range(6):
        await answered_after(0.05)
    assert turns.at_once == turns.MOST
    await answered_after(0.35)                          # neither quick nor piled up
    assert turns.at_once == turns.MOST
    for _ in range(6):
        await answered_after(2.0)
    assert turns.at_once == turns.FEWEST
    await answered_after(0.05)
    assert turns.at_once == turns.FEWEST + 2


async def test_a_piece_that_was_stopped_says_nothing_about_the_line():
    turns = connections.WriteTurns()
    sent = [await turns.send(asyncio.Event().wait) for _ in range(turns.at_once)]
    for task in sent:
        task.cancel()
    await asyncio.wait(sent)
    await asyncio.sleep(0)
    assert turns.at_once == 8 and turns._quickest == float("inf")
    for _ in range(8):                          # every place is free again
        await asyncio.wait_for(turns.send(asyncio.Event().wait), 1)


async def _command(conn):  # noqa: F811
    return await conn.run("true", timeout=30)


async def _size(conn):  # noqa: F811
    return await conn.sftp_size(f"{VOLUME}/there")


async def _read(conn):  # noqa: F811
    return b"".join([chunk async for chunk in conn.sftp_read(f"{VOLUME}/there")])


async def _folder(conn):  # noqa: F811
    async for _block in folder_download.pack(conn, f"{VOLUME}/x", lambda said: None):
        pass


async def _session(conn):  # noqa: F811
    executor = SshExecutor(lambda: conn, instance_id="i-1", session_id="s-1")
    return await executor.run("true", cwd="/", timeout=30)


@pytest.mark.parametrize("start", [_command, _size, _read, _folder, _session])
async def test_it_starts_when_another_one_has_ended(box, conn, full, start):  # noqa: F811
    box.path(f"{VOLUME}/there").write_bytes(b"four")
    waiting = asyncio.create_task(start(conn))
    await until(lambda: box.turned_away > 1)
    assert not waiting.done()
    full()
    await asyncio.wait({waiting}, timeout=10)
    assert waiting.done()
    # The stand-in does not run every command; that it got one is the point.
    refused = waiting.exception()
    assert "same time" not in str(refused) and "open failed" not in str(refused)


@pytest.mark.parametrize("start, error", [
    (_command, ConnectionError), (_folder, ConnectionError),
    (_session, WorkspaceUnavailable), (_size, asyncssh.ChannelOpenError)])
async def test_a_machine_that_stays_full_is_called_that(
        box, conn, full, monkeypatch, start, error):  # noqa: F811
    monkeypatch.setattr(connections, "ROOM_SECONDS", 0.3)
    with pytest.raises(error, match="usually ten.*Try again when one of them"):
        await start(conn)


async def test_a_link_that_is_gone_is_said_at_once(box, conn, full):  # noqa: F811
    """Not after the wait for a free place."""
    waiting = asyncio.create_task(_command(conn))
    await until(lambda: box.turned_away > 1)
    began = time.monotonic()
    box.break_links()
    with pytest.raises(ConnectionError, match="nothing ran"):
        await waiting
    assert time.monotonic() - began < 3


async def test_the_time_of_a_command_counts_from_its_start(box, conn, full):  # noqa: F811
    waiting = asyncio.create_task(conn.run("true", timeout=0.5))
    await asyncio.sleep(1)
    full()
    assert await waiting == (0, "", "")
