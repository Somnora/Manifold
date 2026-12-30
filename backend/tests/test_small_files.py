"""A small file is mostly questions to the machine, and each one takes as long as
the line is slow. The SFTP session of the last file is kept for the next one
(Phase 473; SpareSftp in app/connections.py)."""

import asyncio
import os

import asyncssh
import pytest

import app.connections as connections
import app.mcp_server as mcp_server
from app import uploads
from tests.ssh_box import VOLUME
from tests.test_uploads import backend, box, conn, pieces, sha256, until  # noqa: F401


def still_open(box) -> list:  # noqa: F811
    return [chan for chan in box.transfers if not chan.is_closing()]


async def read(conn, path: str) -> bytes:  # noqa: F811
    return b"".join([chunk async for chunk in conn.sftp_read(path)])


async def test_an_agents_files_go_through_one_session(box, backend, tmp_path):  # noqa: F811
    """A download opened four of them, and an upload two."""
    before = len(box.transfers)
    for n in range(3):
        data = os.urandom(1000 + n)
        (tmp_path / "out").write_bytes(data)
        sent = await mcp_server.upload_file(str(tmp_path / "out"), f"code/{n}.py")
        assert sent["complete"], sent
        came = await mcp_server.download_file(f"code/{n}.py", str(tmp_path / f"in-{n}"))
        assert came["complete"], came
        assert (tmp_path / f"in-{n}").read_bytes() == data
    assert len(box.transfers) - before <= 1


async def test_nobody_waits_for_the_file_of_another_one(box, conn):  # noqa: F811
    for name in ("slow", "quick"):
        box.path(f"{VOLUME}/{name}").write_bytes(name.encode())
    assert await conn.sftp_size(f"{VOLUME}/slow") == 4
    slow = conn.sftp_read(f"{VOLUME}/slow")
    assert await anext(slow) == b"slow"                 # and it is not at its end
    assert await conn.sftp_size(f"{VOLUME}/quick") == 5
    assert len(still_open(box)) == 2
    assert [chunk async for chunk in slow] == []
    assert await conn.sftp_size(f"{VOLUME}/quick") == 5
    await until(lambda: len(still_open(box)) == 1)      # one is kept, not each
    assert len(box.transfers) == 2


async def test_its_place_is_given_back(box, conn, monkeypatch):  # noqa: F811
    monkeypatch.setattr(connections, "KEEP_SFTP_SECONDS", 0.1)
    assert connections.KEEP_SFTP_SECONDS < connections.ROOM_SECONDS
    await conn.sftp_is_folder(VOLUME)
    assert len(still_open(box)) == 1
    await until(lambda: not still_open(box))
    assert conn._spare_sftp._kept is None
    assert await conn.sftp_is_folder(VOLUME)            # with a new one
    assert len(box.transfers) == 2


async def test_one_that_the_machine_ended_is_not_used(box, conn):  # noqa: F811
    await conn.sftp_is_folder(VOLUME)
    box.transfers[0].close()
    await until(lambda: conn._spare_sftp._kept is None)
    assert await conn.sftp_is_folder(VOLUME)


async def test_nor_is_one_of_an_earlier_link(box, conn):  # noqa: F811
    await conn.sftp_is_folder(VOLUME)
    link = conn.ssh_connection()
    box.break_links()
    await until(lambda: conn.ssh_connection() not in (None, link))
    assert await conn.sftp_is_folder(VOLUME)
    # Also when nobody has noticed yet that the link is another one.
    kept = conn._spare_sftp._kept
    conn._spare_sftp._kept = (link, *kept[1:])
    assert await conn.sftp_is_folder(VOLUME)
    assert len(box.transfers) == 3


@pytest.mark.parametrize("how", ["reading", "sending"])
async def test_nor_is_one_that_was_given_up(box, conn, how):  # noqa: F811
    """What was asked in it can still be answered."""
    box.path(f"{VOLUME}/big").write_bytes(bytes(1000))
    if how == "reading":
        chunks = conn.sftp_read(f"{VOLUME}/big", 10)
        await anext(chunks)
        await chunks.aclose()
    else:
        async def breaks_off():
            yield b"half"
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await uploads.receive(conn, f"{VOLUME}/new", breaks_off())
    assert conn._spare_sftp._kept is None
    await until(lambda: not still_open(box))


async def test_who_is_told_that_a_file_is_not_there_can_ask_on(box, conn):  # noqa: F811
    with pytest.raises(FileNotFoundError):
        await conn.sftp_size(f"{VOLUME}/none")
    with pytest.raises(asyncssh.SFTPNoSuchFile):
        await read(conn, f"{VOLUME}/none")
    box.path(f"{VOLUME}/there").write_bytes(b"x")
    assert await read(conn, f"{VOLUME}/there") == b"x"


async def test_nothing_is_asked_twice_for_a_small_upload(box, conn, monkeypatch):  # noqa: F811
    asked = []
    for name in ("stat", "open", "makedirs", "posix_rename", "chmod"):
        def told(self, *args, _real=getattr(asyncssh.SFTPClient, name), _name=name, **kwargs):
            asked.append(_name)
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(asyncssh.SFTPClient, name, told)
    data = b"print()"
    sent = await uploads.receive(conn, f"{VOLUME}/a.py", pieces(data), total=len(data),
                                 sha256=sha256(data))
    assert sent["complete"]
    # Is the name free, is the folder there; how long is it now, is the name
    # still free.
    assert asked == ["stat", "stat", "open", "stat", "stat", "posix_rename"]
