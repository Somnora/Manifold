"""upload_file and download_file while no machine is connected (Phase 509): the
agents' tools, a real web server in front of the app, and the real boto3 against
a small stand-in for Lambda's S3 adapter (tests/s3_box.py)."""

import asyncio
import os

import httpx
import pytest
import uvicorn

import app.mcp_server as mcp_server
from app import main, storage_transfer
from app.lambda_api import FilesystemInfo, MockLambdaClient
from tests.conftest import make_settings
from tests.harness_support import PATIENCE_SECONDS
from tests.s3_box import S3Box
from tests.test_uploads import until

NAMES = ["rows.jsonl", "rows #1 of 100% ü?.jsonl", "a%20b+c&d.txt"]


def disk(name: str) -> FilesystemInfo:
    return FilesystemInfo(id=f"fs-{name}", name=name, mount_point=f"/lambda/nfs/{name}",
                          region="us-east-2", is_in_use=False)


@pytest.fixture
async def cloud(tmp_path, monkeypatch):
    """One filesystem, no machine. `cloud.clouds.filesystems` may get more."""
    monkeypatch.setattr(storage_transfer, "PART_BYTES", 100_000)
    monkeypatch.setattr(storage_transfer, "PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(storage_transfer, "TRIES", 4)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    monkeypatch.setattr(mcp_server, "_without_machine", {})
    monkeypatch.setattr(mcp_server._Upload, "arrived_since", {})
    box = S3Box()
    box.clouds = MockLambdaClient(filesystems=[disk("data")])
    box.keys = True

    def storage(_fs):
        if not box.keys:
            raise ValueError("S3_ACCESS_KEY_ID is not set")
        return box.storage()
    app = main.create_app(make_settings(tmp_path), lambda_client=box.clouds,
                          storage_factory=storage)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="critical"))
    serving = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                 timeout=PATIENCE_SECONDS) as client:
        monkeypatch.setattr(mcp_server, "_client", client)
        yield box
    server.should_exit = True
    await serving
    box.close()


def write(path, data: bytes = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("size", [0, 5, 250_000])
@pytest.mark.parametrize("name", NAMES)
async def test_a_file_there_and_back(cloud, tmp_path, name, size):
    data = os.urandom(size)
    sent = await mcp_server.upload_file(str(write(tmp_path / name, data)), "datasets/")
    assert (sent["path"], sent["bytes"], sent["complete"]) == (
        f"/lambda/nfs/data/datasets/{name}", size, True)
    assert "without an instance" in sent["detail"]
    assert cloud.files == {f"datasets/{name}": data}
    got = await mcp_server.download_file(f"datasets/{name}", f"{tmp_path}/back/")
    assert (got["bytes"], got["complete"]) == (size, True), got
    assert (tmp_path / "back" / name).read_bytes() == data
    assert os.listdir(tmp_path / "back") == [name]


async def test_a_folder_there_and_back(cloud, tmp_path):
    project = tmp_path / "project"
    write(project / "train.py", b"print(1)")
    write(project / "data" / "a b" / "large.bin", os.urandom(250_000))
    write(project / ".env", b"KEY=1")
    (project / "empty").mkdir()
    (project / "link.py").symlink_to("train.py")
    sent = await mcp_server.upload_file(str(project), "scripts/")
    assert (sent["path"], sent["files"]) == ("/lambda/nfs/data/scripts/project", 2)
    assert sorted(sent["left_out"]) == [".env", "link.py"]
    assert set(cloud.files) == {"scripts/project/train.py",
                                "scripts/project/data/a b/large.bin"}
    cloud.put("scripts/project-2/other.py", b"not asked for")

    top = await mcp_server.upload_file(str(project / "data"), "/lambda/nfs/data")
    assert top["path"] == "/lambda/nfs/data/" and "a b/large.bin" in cloud.files
    here = tmp_path / "back"
    got = await mcp_server.download_file("scripts/project", str(here))
    assert (got.get("files"), got.get("complete")) == (2, True), got
    for file in ("train.py", "data/a b/large.bin"):
        assert (here / file).read_bytes() == (project / file).read_bytes()
    # The same again brings only what is not here.
    os.remove(here / "train.py")
    cloud.asked.clear()
    got = await mcp_server.download_file("/lambda/nfs/data/scripts/project/", str(here))
    assert got.get("files") == 2 and (here / "train.py").exists(), got
    assert not [asked for asked in cloud.asked if "large.bin" in asked], cloud.asked


async def test_the_whole_filesystem(cloud, tmp_path):
    for name in ("a.txt", "outputs/", "outputs/b.txt"):
        cloud.put(name, name[:-4].encode())
    got = await mcp_server.download_file("/lambda/nfs/data", f"{tmp_path}/back/")
    assert got["files"] == 2, got
    assert (tmp_path / "back" / "data" / "outputs" / "b.txt").read_bytes() == b"outputs/b"


async def test_no_name_leads_out_of_the_folder(cloud, tmp_path):
    cloud.put("out/good.txt", b"g")
    cloud.put("out/../../bad.txt", b"b")
    got = await mcp_server.download_file("out", f"{tmp_path}/deep/er/here")
    assert (got["files"], got["left_out"]) == (1, ["../../bad.txt"])
    assert not list(tmp_path.rglob("bad.txt"))


async def test_a_file_that_is_here_already_does_not_come_again(cloud, tmp_path):
    cloud.put("a.txt", b"one")
    await mcp_server.download_file("a.txt", f"{tmp_path}/a.txt")
    cloud.asked.clear()
    assert (await mcp_server.download_file("a.txt", f"{tmp_path}/a.txt"))["complete"]
    assert "GET a.txt" not in cloud.asked, cloud.asked
    (tmp_path / "a.txt").write_bytes(b"two")            # as long, and another one
    await mcp_server.download_file("a.txt", f"{tmp_path}/a.txt")
    assert (tmp_path / "a.txt").read_bytes() == b"one"


# -- which filesystem, and why not -----------------------------------------------------


async def test_with_two_filesystems_nobody_guesses(cloud, tmp_path):
    cloud.clouds.filesystems.append(disk("models"))
    file = str(write(tmp_path / "a.txt"))
    said = (await mcp_server.upload_file(file, "in/"))["error"]
    assert "/lambda/nfs/<name>/in/" in said and "data, models" in said
    assert cloud.files == {}
    sent = await mcp_server.upload_file(file, "/lambda/nfs/models/in/")
    assert sent["path"] == "/lambda/nfs/models/in/a.txt", sent


async def test_what_only_a_machine_has(cloud, tmp_path):
    for path in ("/workspace/ephemeral/a.txt", "~/a.txt"):
        said = await mcp_server.download_file(path, f"{tmp_path}/a.txt")
        assert said["error"] == (f"No instance is connected. {path} is on an instance's "
                                 f"own disk, so one has to run for it.")


async def test_without_lambdas_keys_it_says_what_is_missing(cloud, tmp_path):
    cloud.keys = False
    file = write(tmp_path / "a.txt")
    for said in (await mcp_server.upload_file(str(file)),
                 await mcp_server.download_file("a.txt", f"{tmp_path}/b.txt")):
        assert said["error"].startswith("No instance is connected, so this goes through "
                                        "Lambda's S3 file access. S3_ACCESS_KEY_ID is not set")
    assert not (tmp_path / "b.txt").exists()


@pytest.mark.parametrize("place, up, down", [
    ("/lambda/nfs/data", "must be a path below the root", "there is no file on data"),
    ("/lambda/nfs/", "Unknown filesystem ''", "Unknown filesystem ''"),
    ("/lambda/nfs/nope/a.txt", "Available: data", "Available: data"),
    ("../../tasks", "without . and ..", "without . and .."),
    ("/lambda/nfs/data/../a.txt", "without . and ..", "without . and ..")])
async def test_a_place_that_is_none(cloud, tmp_path, place, up, down):
    file = str(write(tmp_path / "a.txt"))
    assert up in (await mcp_server.upload_file(file, place))["error"]
    assert down in (await mcp_server.download_file(place, f"{tmp_path}/b/"))["error"]
    assert cloud.files == {}


async def test_what_is_not_there(cloud, tmp_path):
    said = await mcp_server.download_file("outputs/none.pt", f"{tmp_path}/x/none.pt")
    assert said == {"error": "there is no outputs/none.pt on data"}


# -- breaks, and calls that wait -------------------------------------------------------


async def test_a_download_that_lambda_does_not_finish(cloud, tmp_path, monkeypatch):
    here = write(tmp_path / "a.txt", b"mine")
    cloud.put("a.txt", b"theirs")

    class NobodyThen(storage_transfer.Download):
        def __init__(self, *args):
            super().__init__(*args)
            self.close()
            cloud.gone = 10_000
    monkeypatch.setattr(storage_transfer, "Download", NobodyThen)
    said = await mcp_server.download_file("a.txt", str(here))
    assert "download interrupted" in said["error"], said
    assert "what arrived is kept" not in said["error"], said
    assert here.read_bytes() == b"mine" and os.listdir(tmp_path).count("a.txt.part") == 0


async def test_a_folder_that_lambda_does_not_take_as_a_whole(cloud, tmp_path, monkeypatch):
    write(tmp_path / "set" / "1.txt")
    write(tmp_path / "set" / "2.txt")
    receive = storage_transfer.receive

    async def nobody_for_the_second(storage, key, *args, **more):
        if key.endswith("2.txt"):
            cloud.gone = 10_000
        await receive(storage, key, *args, **more)
    monkeypatch.setattr(storage_transfer, "receive", nobody_for_the_second)
    said = await mcp_server.upload_file(str(tmp_path / "set"), "in/")
    assert said["error"].endswith(" (1 of 2 files are there)"), said


async def test_it_goes_on_between_two_calls(cloud, tmp_path, monkeypatch):
    """Also when a machine is connected meanwhile, which would be asked now."""
    file = write(tmp_path / "large.bin", os.urandom(350_000))
    may_go_on = asyncio.Event()
    receive = storage_transfer.receive

    async def slowly(storage, key, chunks, total, *, replace):
        async def waiting():
            async for chunk in chunks:
                await may_go_on.wait()
                yield chunk
        await receive(storage, key, waiting(), total, replace=replace)
    monkeypatch.setattr(storage_transfer, "receive", slowly)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", mcp_server.FILE_MARGIN_SECONDS + 0.5)
    first = await mcp_server.upload_file(str(file), "in/")
    assert first["complete"] is False and first["total_bytes"] == 350_000, first
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)

    async def nobody(*_args, **_more):
        raise AssertionError("where it goes is known")
    with monkeypatch.context() as patch:
        patch.setattr(mcp_server, "_call", nobody)
        assert await mcp_server._pick_place(
            None, "in/", "upload_file", "",
            {"local_path": str(file), "remote_path": "in/"}) == ("filesystem data", "in/")
        with pytest.raises(AssertionError):         # another file asks anew
            await mcp_server._pick_place(None, "in/", "upload_file", "", {"local_path": "b"})
    asks = asyncio.create_task(mcp_server.upload_file(str(file), "in/"))
    await asyncio.sleep(0.1)
    may_go_on.set()
    assert (await asks)["complete"] is True
    assert cloud.files == {"in/large.bin": file.read_bytes()}
    # A third call that comes to ask is told, and does not send it again.
    cloud.asked.clear()
    assert "It was all there" in (await mcp_server.upload_file(str(file), "in/"))["detail"]
    assert not [asked for asked in cloud.asked if asked.startswith(("PUT", "POST"))]


async def test_it_can_be_given_up(cloud, tmp_path, monkeypatch):
    file = write(tmp_path / "large.bin", os.urandom(350_000))
    never = asyncio.Event()
    receive = storage_transfer.receive

    async def stuck(storage, key, chunks, total, *, replace):
        async def some():
            async for chunk in chunks:
                yield chunk
                await never.wait()
        await receive(storage, key, some(), total, replace=replace)
    monkeypatch.setattr(storage_transfer, "receive", stuck)
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", mcp_server.FILE_MARGIN_SECONDS + 0.5)
    assert (await mcp_server.upload_file(str(file), "in/"))["complete"] is False
    assert await mcp_server.upload_file(str(file), "in/", stop=True) == {"stopped": True}
    assert "no upload" in (await mcp_server.upload_file(str(file), "in/", stop=True))["error"]
    never.set()
    assert cloud.files == {}
