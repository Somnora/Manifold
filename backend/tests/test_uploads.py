"""Uploads of any size (Phase 138), over a real SSH and SFTP connection
(tests/ssh_box.py)."""

import asyncio
import hashlib
import os
import posixpath

import asyncssh
import httpx
import pytest
from starlette.requests import ClientDisconnect

import app.mcp_server as mcp_server
from app import uploads
from app.connections import ManagedConnection
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import VOLUME, Box
from tests.test_connection import SSH

MIB = 1024 * 1024

# upload_file asks how much is there only for a file above 8 MiB.
SIZES = pytest.mark.parametrize("size", [10, 10 * MIB])


@pytest.fixture
async def box(tmp_path):
    async with Box(tmp_path / "box") as box:
        yield box


@pytest.fixture
async def conn(box):
    conn = ManagedConnection("box", SSH, connect_fn=box.connect)
    conn.start()
    await until(lambda: conn.state.value == "connected")
    yield conn
    await conn.close()


async def until(true) -> None:
    async with asyncio.timeout(PATIENCE_SECONDS):
        while not true():
            await asyncio.sleep(0.01)


async def pieces(data: bytes, size: int = 65536):
    for i in range(0, len(data), size):
        yield data[i:i + size]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- what is on the box, and when ------------------------------------------------


async def test_a_file_has_its_name_only_when_all_of_it_is_there(box, conn):
    data, path = os.urandom(20 * MIB), f"{VOLUME}/inbox/big.tar"
    seen = []

    async def chunks():
        async for piece in pieces(data):
            seen.append(box.path(path).exists())
            yield piece

    result = await uploads.receive(conn, path, chunks(), total=len(data),
                                   sha256=sha256(data))
    assert result == {"path": path, "bytes": len(data), "complete": True}
    assert not any(seen)
    assert box.path(path).read_bytes() == data
    assert os.listdir(box.path(f"{VOLUME}/inbox")) == ["big.tar"]


async def test_a_broken_upload_leaves_the_old_file_alone(box, conn):
    path = f"{VOLUME}/config.yaml"
    box.path(path).write_bytes(b"the version that works")

    async def broken():
        yield b"half of the n"
        raise ClientDisconnect

    with pytest.raises(ClientDisconnect):
        await uploads.receive(conn, path, broken())
    assert box.path(path).read_bytes() == b"the version that works"
    assert not conn.uploading


async def test_what_arrived_before_a_break_is_not_sent_again(box, conn):
    data, path = os.urandom(30 * MIB), f"{VOLUME}/big.tar"

    async def broken():
        async for piece in pieces(data[:25 * MIB]):
            yield piece
        box.break_links()
        yield data[25 * MIB:]

    with pytest.raises(ConnectionError):
        await uploads.receive(conn, path, broken(), total=len(data))
    await until(lambda: conn.state.value == "connected")

    there = await uploads.arrived(conn, path, len(data), checksums=True)
    # Three writes of 8 MiB were acknowledged. The last of them is sent
    # again, because nothing tells an acknowledged write from a broken one.
    assert there["arrived_bytes"] == 16 * MIB
    assert there["arrived_sha256"] == sha256(data[:16 * MIB])
    assert "file_sha256" not in there

    result = await uploads.receive(
        conn, path, pieces(data[16 * MIB:]), offset=16 * MIB, total=len(data),
        sha256=sha256(data))
    assert result["complete"]
    assert box.path(path).read_bytes() == data


@pytest.mark.parametrize("error", [
    asyncssh.SFTPConnectionLost("Connection lost"),
    asyncssh.SFTPNoConnection("Connection not open"),
    asyncssh.ConnectionLost("Server not responding to keepalive"),
    ConnectionResetError(54, "Connection reset by peer"),
    BrokenPipeError(32, "Broken pipe"),
], ids=lambda error: type(error).__name__)
async def test_a_lost_link_is_called_that(conn, error):
    """All five came out of broken uploads here, for the same event."""
    with pytest.raises(ConnectionError, match="the connection to box was lost"):
        async with conn.sftp():
            raise error


async def test_a_hole_is_not_taken_for_what_arrived(box, conn):
    """One write of 8 MiB travels as many small ones. When one of them fails,
    later ones have been written: the file is long enough and has a hole."""
    data, path = os.urandom(24 * MIB), f"{VOLUME}/big.tar"
    box.fail_at = 9 * MIB
    with pytest.raises(asyncssh.SFTPFailure):
        await uploads.receive(conn, path, pieces(data), total=len(data))
    part = box.path(path + ".part").read_bytes()
    assert len(part) > 10 * MIB
    assert part != data[:len(part)]

    there = await uploads.arrived(conn, path, len(data), checksums=True)
    assert 0 < there["arrived_bytes"] <= 8 * MIB
    assert there["arrived_sha256"] == sha256(data[:there["arrived_bytes"]])


async def test_a_wrong_file_never_gets_the_name(box, conn):
    path = f"{VOLUME}/model.bin"
    with pytest.raises(uploads.UploadRefused) as refused:
        await uploads.receive(conn, path, pieces(b"what came in"),
                              sha256=sha256(b"what was sent"))
    assert refused.value.status == 409
    assert "It was removed; send the file again" in refused.value.message
    assert os.listdir(box.path(VOLUME)) == []

    # More than was announced is not cut off, it is refused.
    with pytest.raises(uploads.UploadRefused, match="More bytes came in"):
        await uploads.receive(conn, path, pieces(b"12345"), total=4)
    assert not box.path(path).exists()

    # The rest of a longer file does not stay behind the end of this one.
    box.path(path + ".part").write_bytes(b"0123456789")
    with pytest.raises(uploads.UploadRefused, match="10 bytes instead of 5"):
        await uploads.receive(conn, path, pieces(b"234"), offset=2, total=5)
    assert os.listdir(box.path(VOLUME)) == []


async def test_an_upload_does_not_go_on_beyond_what_is_there(box, conn):
    path = f"{VOLUME}/a.bin"
    box.path(path + ".part").write_bytes(b"123")
    with pytest.raises(uploads.UploadRefused, match="holds 3 bytes"):
        await uploads.receive(conn, path, pieces(b"x"), offset=5, total=6)
    # A part that is longer than the whole file is a part of another file.
    there = await uploads.arrived(conn, path, 2)
    assert there == {"path": path, "arrived_bytes": 0}


async def test_a_folder_is_not_a_place_for_a_file(box, conn):
    box.path(f"{VOLUME}/inbox").mkdir()
    for call in (uploads.receive(conn, f"{VOLUME}/inbox", pieces(b"x")),
                 uploads.arrived(conn, f"{VOLUME}/inbox", 1)):
        with pytest.raises(uploads.UploadRefused, match="end the path with a slash"):
            await call
    assert os.listdir(box.path(VOLUME)) == ["inbox"]


async def test_a_replaced_script_stays_executable(box, conn):
    path = f"{VOLUME}/run.sh"
    box.path(path).write_text("echo old\n")
    box.path(path).chmod(0o755)
    await uploads.receive(conn, path, pieces(b"echo new\n"))
    assert box.path(path).read_text() == "echo new\n"
    assert box.path(path).stat().st_mode & 0o777 == 0o755


async def test_two_uploads_never_write_one_file_at_once(box, conn, monkeypatch):
    path, go = f"{VOLUME}/a.bin", asyncio.Event()

    async def slow():
        yield b"first "
        await go.wait()
        yield b"upload"

    first = asyncio.create_task(uploads.receive(conn, path, slow()))
    await until(lambda: conn.uploading)
    monkeypatch.setattr(uploads, "OTHER_WRITER_SECONDS", 0.2)
    with pytest.raises(uploads.UploadRefused, match="Another upload is writing"):
        await uploads.receive(conn, path, pieces(b"second"))

    # The second one waits for a first one that is about to end.
    monkeypatch.setattr(uploads, "OTHER_WRITER_SECONDS", PATIENCE_SECONDS)
    second = asyncio.create_task(uploads.receive(conn, path, pieces(b"second")))
    await asyncio.sleep(0.2)
    go.set()
    assert (await first)["bytes"] == 12
    await second
    assert box.path(path).read_bytes() == b"second"


async def test_a_name_with_quotes_and_spaces_is_only_a_name(box, conn):
    path = f"{VOLUME}/it's $(touch oops) & more.bin"
    await uploads.receive(conn, path, pieces(b"x"), sha256=sha256(b"x"))
    assert os.listdir(box.path(VOLUME)) == [posixpath.basename(path)]


# -- upload_file, the agents' tool -----------------------------------------------


@pytest.fixture
async def backend(box, tmp_path, mock_client, mock_storage, mock_sidecar,
                  monkeypatch):
    """The real app with one instance, which is the box, and the agents'
    tools connected to it."""
    from asgi_lifespan import LifespanManager

    from app.main import create_app
    from tests.conftest import make_settings
    from tests.test_files import _launch_connected_async

    app = create_app(
        make_settings(tmp_path), lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=lambda host: box.connect,
        sidecar_factory=lambda conn: mock_sidecar)
    monkeypatch.setattr(mcp_server, "FILE_RETRY_SECONDS", 0.05)
    async with LifespanManager(app) as manager:
        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=manager.app),
                base_url="http://manifold.test") as client:
            monkeypatch.setattr(mcp_server, "_client", client)
            app.state.instance_id = await _launch_connected_async(app, mock_client)
            yield app
            for upload in list(mcp_server._Upload.running.values()):
                upload.task.cancel()
                await asyncio.wait({upload.task})


def audit(app, action: str) -> list[str]:
    return [row["detail"] for row in app.state.orchestrator.db.list_audit(limit=200)
            if row["action"] == action]


async def test_a_large_file_is_one_call(box, backend, tmp_path):
    data = os.urandom(30 * MIB + 5)
    (tmp_path / "big.tar").write_bytes(data)
    result = await mcp_server.upload_file(str(tmp_path / "big.tar"), "sets/")
    assert result == {"path": f"{VOLUME}/sets/big.tar", "bytes": len(data),
                      "complete": True}
    assert box.path(result["path"]).read_bytes() == data
    assert len(audit(backend, "file_upload")) == 1

    # Sent again, it is found to be there.
    before = box.written
    assert await mcp_server.upload_file(
        str(tmp_path / "big.tar"), "sets/") == result
    assert box.written == before


async def test_an_upload_goes_on_between_two_calls(box, backend, tmp_path,
                                                   monkeypatch):
    data = os.urandom(20 * MIB)
    local = tmp_path / "big.tar"
    local.write_bytes(data)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()

    first = await mcp_server.upload_file(str(local), "inbox/")
    assert first["complete"] is False
    assert first["total_bytes"] == len(data)
    assert "goes on by itself" in first["detail"]
    assert not box.path(f"{VOLUME}/inbox/big.tar").exists()

    # Nobody calls, and it is finished all the same.
    box.may_write.set()
    await until(box.path(f"{VOLUME}/inbox/big.tar").exists)
    await until(lambda: not mcp_server._Upload.running)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    last = await mcp_server.upload_file(str(local), "inbox/")
    assert last["complete"] is True
    assert box.written == len(data)
    assert box.path(last["path"]).read_bytes() == data


async def test_a_broken_connection_costs_the_last_write_only(box, backend,
                                                             tmp_path):
    data = os.urandom(40 * MIB)
    (tmp_path / "big.tar").write_bytes(data)
    call = asyncio.create_task(
        mcp_server.upload_file(str(tmp_path / "big.tar"), "inbox/"))
    await until(lambda: box.written > 20 * MIB)
    box.break_links()
    result = await call
    assert result.get("complete"), result
    assert box.path(result["path"]).read_bytes() == data
    # Two writes at the most: the one that broke and the one before it.
    assert len(data) < box.written <= len(data) + 2 * uploads.WRITE_BYTES


async def test_a_new_session_goes_on_where_the_old_one_stopped(box, backend,
                                                               tmp_path):
    data = os.urandom(40 * MIB)
    (tmp_path / "big.tar").write_bytes(data)
    call = asyncio.create_task(
        mcp_server.upload_file(str(tmp_path / "big.tar"), "inbox/"))
    await until(lambda: box.written > 24 * MIB)
    [upload] = mcp_server._Upload.running.values()
    upload.task.cancel()                       # the agent's session ends
    with pytest.raises(asyncio.CancelledError):
        await call

    box.written = 0
    result = await mcp_server.upload_file(str(tmp_path / "big.tar"), "inbox/")
    assert box.path(result["path"]).read_bytes() == data
    assert box.written <= 32 * MIB


async def test_the_start_of_an_older_version_is_not_kept(box, backend, tmp_path):
    old, new = os.urandom(24 * MIB), os.urandom(24 * MIB)
    place = box.path(f"{VOLUME}/inbox/big.tar")
    place.parent.mkdir()
    (place.parent / "big.tar.part").write_bytes(old[:20 * MIB])
    place.write_bytes(old)                     # and one of the same size
    (tmp_path / "big.tar").write_bytes(new)
    result = await mcp_server.upload_file(str(tmp_path / "big.tar"), "inbox/")
    assert result["complete"] is True
    assert place.read_bytes() == new
    assert box.written == len(new)


async def test_a_file_that_changed_is_sent_as_it_is_now(box, backend, tmp_path,
                                                        monkeypatch):
    local = tmp_path / "big.tar"
    local.write_bytes(os.urandom(20 * MIB))
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()
    assert not (await mcp_server.upload_file(str(local), "inbox/"))["complete"]

    new = os.urandom(21 * MIB)
    local.write_bytes(new)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    call = asyncio.create_task(mcp_server.upload_file(str(local), "inbox/"))
    await asyncio.sleep(0.2)
    box.may_write.set()
    result = await call
    assert result["bytes"] == len(new)
    assert box.path(result["path"]).read_bytes() == new


async def test_an_upload_can_be_stopped(box, backend, tmp_path, monkeypatch):
    local = tmp_path / "big.tar"
    local.write_bytes(os.urandom(20 * MIB))
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()
    await mcp_server.upload_file(str(local), "inbox/")
    # It goes on after the call, so its file may come a little later.
    await until(box.path(f"{VOLUME}/inbox/big.tar.part").exists)
    assert os.listdir(box.path(f"{VOLUME}/inbox")) == ["big.tar.part"]

    stop = asyncio.create_task(
        mcp_server.upload_file(str(local), "inbox/", stop=True))
    await asyncio.sleep(0.2)
    box.may_write.set()                 # the write it was in ends first
    assert await stop == {"stopped": True}
    assert not mcp_server._Upload.running
    assert os.listdir(box.path(f"{VOLUME}/inbox")) == []
    again = await mcp_server.upload_file(str(local), "inbox/", stop=True)
    assert again == {"error": "no upload to inbox/big.tar is running, and "
                              "nothing of one is left there"}


@SIZES
async def test_an_older_app_is_named_as_the_reason(tmp_path, monkeypatch, size):
    """It knows only POST on this path. A GET falls through to its website,
    whose 404 is a page."""
    def older(request):
        if request.url.path == "/audit/agent":
            return httpx.Response(201, json={})
        if request.method == "GET":
            return httpx.Response(404, html="<!DOCTYPE html><html>...</html>")
        return httpx.Response(405, json={"detail": "Method Not Allowed"})

    (tmp_path / "a.bin").write_bytes(b"x" * size)
    async with httpx.AsyncClient(transport=httpx.MockTransport(older),
                                 base_url="http://test") as client:
        monkeypatch.setattr(mcp_server, "_client", client)
        for stop in (False, True):
            result = await mcp_server.upload_file(
                str(tmp_path / "a.bin"), "inbox/", instance_id="i-1", stop=stop)
            assert "Manifold app is older than this tool" in result["error"]


@SIZES
async def test_an_unmounted_volume_is_refused_at_once(box, backend, tmp_path,
                                                      monkeypatch, size):
    monkeypatch.setattr(mcp_server, "FILE_RETRY_SECONDS", 3600)
    box.mounted = False
    (tmp_path / "a.bin").write_bytes(b"x" * size)
    result = await mcp_server.upload_file(str(tmp_path / "a.bin"), "inbox/")
    assert "is not a mounted filesystem" in result["error"]
    assert "Nothing was uploaded and nothing was lost" in result["error"]
    assert os.listdir(box.path(VOLUME)) == []
    assert audit(backend, "file_upload") == []
