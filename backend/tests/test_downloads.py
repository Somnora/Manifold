"""Files that come from an instance (Phase 165), over a real SSH connection
(tests/ssh_box.py) and a real web server, so that both can break."""

import asyncio
import contextlib
import hashlib
import os

import httpx
import pytest
import uvicorn

import app.mcp_server as mcp_server
from app import main
from app.lambda_api import MockLambdaClient
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from tests.conftest import make_settings
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import VOLUME, Box
from tests.test_files import _launch_connected_async
from tests.test_uploads import MIB, sha256, until

MODEL = f"{VOLUME}/outputs/model.pt"


@pytest.fixture
async def box(tmp_path, monkeypatch):
    """A box with a model on it."""
    async with connected(Box(tmp_path / "box"), tmp_path, monkeypatch) as box:
        box.new = os.urandom(20 * MIB)
        box.path(MODEL).parent.mkdir()
        box.path(MODEL).write_bytes(box.new)
        yield box


@contextlib.asynccontextmanager
async def connected(box, tmp_path, monkeypatch,
                    sidecar=lambda conn: MockSidecarClient()):
    """The app in front of a box, and the agents' tools connected to the app."""
    clouds = MockLambdaClient()
    async with box:
        app = main.create_app(
            make_settings(tmp_path), lambda_client=clouds,
            storage_factory=lambda fs: MockStorage(),
            connect_fn=lambda host: box.connect,
            sidecar_factory=sidecar)
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="critical"))
        serving = asyncio.create_task(server.serve())
        await until(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                     timeout=PATIENCE_SECONDS) as client:
            monkeypatch.setattr(mcp_server, "_client", client)
            monkeypatch.setattr(mcp_server, "FILE_RETRY_SECONDS", 0.05, raising=False)
            # A busy computer may need longer than a client would wait.
            monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
            box.app, box.client = app, client
            box.id = await _launch_connected_async(app, clouds)
            yield box
            for download in list(mcp_server._Download.running.values()):
                download.task.cancel()
                await asyncio.wait({download.task})
        box.may_read.set()
        server.should_exit = True
        await serving


@pytest.fixture
def here(tmp_path):
    (tmp_path / "here").mkdir()
    return tmp_path / "here" / "model.pt"


def fetch(here, **options):
    return asyncio.create_task(
        mcp_server.download_file("outputs/model.pt", str(here), **options))


# -- the file is the one that is there ----------------------------------------------


@pytest.mark.parametrize("size", [1, 5 * MIB, 20 * MIB, 25 * MIB])
async def test_what_is_left_of_another_file_is_not_kept(box, here, size):
    """An older version, or another file with that name. It got the new
    file's end, and `complete: true`."""
    (here.parent / "model.pt.part").write_bytes(os.urandom(size))
    assert await fetch(here) == {
        "local_path": str(here), "bytes": 20 * MIB, "complete": True}
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert os.listdir(here.parent) == ["model.pt"]


async def test_a_model_that_is_saved_again_meanwhile(box, here):
    """A training run writes a checkpoint of the same size again."""
    newer = os.urandom(20 * MIB)

    def saves(offset):
        if offset >= 16 * MIB:
            box.on_read = None
            box.path(MODEL).write_bytes(newer)

    box.on_read = saves
    assert (await fetch(here))["complete"]
    assert sha256(here.read_bytes()) == sha256(newer)


async def test_a_file_that_is_never_the_same(box, here):
    def saves(offset):
        if offset >= 16 * MIB:
            box.path(MODEL).write_bytes(os.urandom(20 * MIB))

    box.on_read = saves
    result = await fetch(here)
    assert "changed on the instance" in result["error"]
    assert not here.exists()


async def test_a_log_that_grows_meanwhile_is_no_other_file(box, here):
    def writes(offset):
        with open(box.path(MODEL), "ab") as log:
            log.write(b"one more line\n")

    box.on_read = writes
    result = await fetch(here)
    assert result["bytes"] == 20 * MIB
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert box.sent == 20 * MIB


async def test_an_empty_file(box, here):
    box.path(MODEL).write_bytes(b"")
    assert (await fetch(here))["bytes"] == 0
    assert here.read_bytes() == b""


# -- between two calls, and after a break ---------------------------------------------


async def test_two_calls_at_once_are_one_download(box, here):
    """An agent that got no answer asks again. Both wrote to one file."""
    both = await asyncio.gather(fetch(here), fetch(here))
    assert both[0] == both[1] and both[0]["complete"]
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert box.sent == 20 * MIB


async def test_it_goes_on_between_two_calls(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_read.clear()
    first = await fetch(here)
    assert first["complete"] is False and "goes on by itself" in first["detail"]
    assert not here.exists()

    box.may_read.set()
    await until(here.exists)                             # and nobody called
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    # The call that comes to wait is told so. It got all of it once more.
    assert await fetch(here) == {"local_path": str(here), "bytes": 20 * MIB,
                                 "complete": True}
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert box.sent == 20 * MIB


@pytest.mark.parametrize("old", ["same size", "shorter", "longer", "empty"])
async def test_another_file_that_is_here_is_replaced(box, here, old):
    here.write_bytes({"same size": b"x" * len(box.new), "shorter": box.new[:-1],
                      "longer": box.new + b"x", "empty": b""}[old])
    assert (await fetch(here))["bytes"] == 20 * MIB
    assert sha256(here.read_bytes()) == sha256(box.new)


async def test_a_broken_link_costs_one_piece(box, here):
    box.break_at = 13 * MIB
    assert (await fetch(here))["complete"]
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert box.sent <= 28 * MIB


async def test_a_new_session_goes_on_where_the_old_one_stopped(box, here):
    (here.parent / "model.pt.part").write_bytes(box.new[:15 * MIB])
    assert (await fetch(here))["complete"]
    assert sha256(here.read_bytes()) == sha256(box.new)
    assert box.sent == 5 * MIB


async def test_it_can_be_stopped(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_read.clear()
    (here.parent / "model.pt.part").write_bytes(box.new[:MIB])
    assert not (await fetch(here))["complete"]
    assert await fetch(here, stop=True) == {"stopped": True}
    assert not mcp_server._Download.running and os.listdir(here.parent) == []
    assert "no download" in (await fetch(here, stop=True))["error"]


# -- where it goes ------------------------------------------------------------------


async def test_a_place_in_the_home_folder(box, here, monkeypatch):
    """`~` made a folder with that name where the tools run."""
    monkeypatch.setenv("HOME", str(here.parent))
    monkeypatch.setenv("USERPROFILE", str(here.parent))
    result = await mcp_server.download_file("outputs/model.pt", "~/new/model.pt")
    assert result["local_path"] == str(here.parent / "new" / "model.pt")
    assert sha256((here.parent / "new" / "model.pt").read_bytes()) == sha256(box.new)


@pytest.mark.parametrize("folder", ["", "/", "/new/"])
async def test_a_folder_is_a_place_for_a_file(box, here, folder):
    """It failed after all of it had come."""
    result = await mcp_server.download_file(
        "outputs/model.pt", str(here.parent) + folder)
    assert result["complete"], result
    [found] = here.parent.rglob("model.pt")
    assert sha256(found.read_bytes()) == sha256(box.new) and result["local_path"] == str(found)


async def test_a_disk_without_room_is_said_first(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "KEEP_FREE_BYTES", 1 << 60)
    result = await fetch(here)
    assert "does not fit on this computer" in result["error"]
    assert os.listdir(here.parent) == []


async def test_a_file_that_is_not_there(box, here):
    result = await mcp_server.download_file("outputs/nope.pt", str(here))
    assert "nope.pt not found" in result["error"]
    assert os.listdir(here.parent) == []


async def test_an_app_that_cannot_compare_is_named(box, here, monkeypatch):
    """An older one takes no notice of the checksum."""
    (here.parent / "model.pt.part").write_bytes(os.urandom(MIB))
    client = httpx.AsyncClient(base_url="http://old", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={"X-File-Size": "20"}, content=b"")))
    monkeypatch.setattr(mcp_server, "_client", client)
    result = await fetch(here, instance_id=box.id)
    assert "older than this tool" in result["error"]
    assert not here.exists()


async def test_nobody_waits_for_an_app_that_cannot_compare(box, here, monkeypatch):
    """All of it had come from version 0.3.3, and it was tried 20 times."""
    asked = []

    def old(request):
        if not request.url.path.endswith("/files/download"):
            return httpx.Response(404, json={"detail": "Not Found"})
        asked.append(str(request.url))
        start = int(request.url.params["offset"])
        return httpx.Response(200, headers={"X-File-Size": "5"}, content=b"hello"[start:])

    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        base_url="http://old", transport=httpx.MockTransport(old)))
    result = await fetch(here, instance_id=box.id)
    assert "older than this tool" in result["error"] and "5 bytes" in result["error"]
    assert len(asked) == 2 and not here.exists()


# -- the route, which the dashboard uses too ----------------------------------------


async def test_a_machine_is_in_use_while_a_file_comes(box, monkeypatch):
    """Only the start of a download counted. One that took longer than the
    idle limit lost its machine in the middle."""
    dispatcher = box.app.state.dispatcher
    now = [1000.0]
    monkeypatch.setattr(dispatcher, "_clock", lambda: now[0])

    def time_goes_by(_offset):                # five reads: twice the idle limit
        now[0] += dispatcher.settings.idle.timeout_seconds * 0.4

    async def look():
        while True:
            await dispatcher._check_idle()
            await asyncio.sleep(0.001)

    dispatcher.touch_activity(box.id)
    box.on_read = time_goes_by
    looking = asyncio.create_task(look())
    answer = await box.client.get(f"/instances/{box.id}/files/download",
                                  params={"path": "outputs/model.pt"})
    looking.cancel()
    assert sha256(answer.content) == sha256(box.new)
    assert now[0] > 1000 + dispatcher.settings.idle.timeout_seconds * 1.5
    assert box.id in box.app.state.orchestrator.connections


async def test_a_browser_knows_how_much_is_coming(box):
    answer = await box.client.get(f"/instances/{box.id}/files/download",
                                  params={"path": "outputs/model.pt", "offset": 5 * MIB})
    assert answer.headers["content-length"] == str(15 * MIB)
    assert sha256(answer.content) == sha256(box.new[5 * MIB:])


async def test_a_browser_is_told_that_a_download_broke_off(box):
    """What had come looked like the whole file."""
    box.break_at = 13 * MIB
    with pytest.raises(httpx.RemoteProtocolError):
        await box.client.get(f"/instances/{box.id}/files/download",
                             params={"path": "outputs/model.pt"})


async def test_any_name_can_be_downloaded(box):
    name = 'モデル "v1".pt'
    box.path(f"{VOLUME}/outputs/{name}").write_bytes(b"x")
    answer = await box.client.get(f"/instances/{box.id}/files/download",
                                  params={"path": f"outputs/{name}"})
    assert answer.status_code == 200 and answer.content == b"x"
    assert "filename*=utf-8''%E3%83%A2" in answer.headers["content-disposition"]


async def test_asked_first_it_says_whether_a_file_can_be_had(box):
    """A refused download took the place of the page, and the desktop app has
    no way back."""
    async def ask(path):
        return await box.client.get(f"/instances/{box.id}/files/download",
                                    params={"path": path, "check": True})

    assert (await ask("outputs/model.pt")).json() == {"path": MODEL, "size_bytes": 20 * MIB}
    assert (await ask("outputs/nope.pt")).status_code == 404
    box.path(MODEL).chmod(0)
    refused = await ask("outputs/model.pt")
    assert refused.status_code == 502 and "may not read" in refused.json()["detail"]
    assert box.sent == 0
