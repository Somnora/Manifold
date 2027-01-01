"""Phase 647: the Storage page shows folders with their sizes, and deletes a whole one."""

import io
import tarfile
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import storage_folders
from app.data_safety import backup_destination
from app.main import create_app
from app.storage import LIST_LIMIT, MockStorage, StorageError
from tests.conftest import make_settings, wait_for_launch_status
from tests.s3_box import S3Box

FILES = {
    "readme.txt": 5,
    "models/base.gguf": 100,
    "models/support/config.json": 1,
    "models/support/model.safetensors": 1000,
    "models/support/more/x.bin": 7,
    "models-old/x": 3,
    "empty/": 0,
}


@pytest.fixture
def box():
    box = S3Box()
    yield box
    box.close()


@pytest.fixture(params=["demo", "s3"])
def storage(request, box):
    """The demo's own and the real one have to say the same."""
    if request.param == "demo":
        return MockStorage(dict(FILES))
    for key, size in FILES.items():
        box.put(key, b"x" * size)
    return box.storage()


def keys(storage) -> list[str]:
    return [f.key for f in storage.list_files()]


def test_a_folder_says_what_is_in_it(storage):
    top = storage_folders.look_in(storage, "")
    assert {f["name"]: (f["files"], f["size_bytes"]) for f in top["folders"]} == {
        "models": (4, 1108), "models-old": (1, 3), "empty": (0, 0)}
    assert [f["key"] for f in top["files"]] == ["readme.txt"] and "only_first" not in top
    models = storage_folders.look_in(storage, "models/")
    assert [(f["name"], f["files"]) for f in models["folders"]] == [("support", 3)]
    assert [f["key"] for f in models["files"]] == ["models/base.gguf"]
    assert models["folders"][0]["last_modified"] == max(
        f.last_modified for f in storage.list_files("models/support/"))
    nothing = storage_folders.look_in(storage, "empty/")
    assert nothing["folders"] == nothing["files"] == []


def test_a_file_is_found_by_a_part_of_its_name(storage):
    found = storage_folders.look_in(storage, "", " SafeTensors ")
    assert [f["key"] for f in found["files"]] == ["models/support/model.safetensors"]
    assert found["folders"] == []
    # What the name of the open folder says is no find.
    assert storage_folders.look_in(storage, "models/", "models")["files"] == []


def test_a_folder_is_deleted_and_nothing_else(storage):
    done = storage_folders.delete(storage, "models/", 4)
    assert done == {"deleted": "models/", "files": 4, "size_bytes": 1108}
    assert keys(storage) == ["empty/", "models-old/x", "readme.txt"]
    storage_folders.delete(storage, "empty/", 0)
    assert keys(storage) == ["models-old/x", "readme.txt"]


@pytest.mark.parametrize("folder, files, why", [
    ("models/", 3, "has 4 files now, and had 3"),
    ("models", 4, "is no folder"), ("", 7, "is no folder"), ("/", 7, "is no folder"),
])
def test_what_is_not_deleted(storage, folder, files, why):
    with pytest.raises(storage_folders.NotDeleted, match=why):
        storage_folders.delete(storage, folder, files)
    assert keys(storage) == sorted(FILES)


@pytest.fixture
def crowded():
    """More files than are listed, and the list ends in the middle of `img`."""
    return MockStorage({"a/1": 2, "a/2": 3, **{f"img/{i:06}.png": 1 for i in range(LIST_LIMIT)},
                        "z/1": 1, "last.txt": 1})


def test_a_folder_that_was_not_counted_says_so(crowded):
    top = storage_folders.look_in(crowded, "")
    assert {f["name"]: (f["files"], f["size_bytes"]) for f in top["folders"]} == {
        "a": (2, 5), "img": (None, None), "z": (None, None)}
    assert [f["key"] for f in top["files"]] == ["last.txt"] and "only_first" not in top
    # One with too many files right in it is cut, and says it.
    crowded.files["img/one more.png"] = 1
    assert len(storage_folders.look_in(crowded, "img/")["files"]) == LIST_LIMIT
    assert storage_folders.look_in(crowded, "img/")["only_first"] == LIST_LIMIT
    with pytest.raises(storage_folders.NotDeleted, match="more than 5,000 files"):
        storage_folders.delete(crowded, "img/", LIST_LIMIT + 1)
    assert len(crowded.list_files("img/")) == LIST_LIMIT + 1


def test_a_list_in_another_order_is_not_counted_on(crowded, monkeypatch):
    listed = crowded.list_files("", LIST_LIMIT + 1)
    monkeypatch.setattr(crowded, "list_files", lambda *_: listed[::-1])
    assert {f["files"] for f in storage_folders.look_in(crowded, "")["folders"]} == {None}


def test_it_stops_when_the_storage_does(monkeypatch):
    storage = MockStorage({f"x/{i:03}": 1 for i in range(200)})
    delete, lock, asked = storage.delete_file, threading.Lock(), []

    def until_then(key):
        with lock:
            asked.append(key)
            if len(asked) > 20:
                raise StorageError("silent", "Lambda said nothing.")
            delete(key)

    monkeypatch.setattr(storage, "delete_file", until_then)
    with pytest.raises(storage_folders.PartlyDeleted) as said:
        storage_folders.delete(storage, "x/", 200)
    assert said.value.gone == 20 and len(storage.files) == 180
    assert len(asked) <= 20 + storage_folders.AT_ONCE
    assert "20 of the 200 files in x/ were deleted" in str(said.value)
    assert "load the list again" in str(said.value) and said.value.status == 504


def test_over_http(client, mock_storage):
    db = client.app.state.orchestrator.db
    mock_storage.files.clear()
    mock_storage.files.update({**FILES, "ephemeral-backup/2026-12-30-l1/out.bin": 9})
    db.record_saved_copies("manifold-data", 9)
    where = {"filesystem": "manifold-data"}
    top = client.get("/storage/folder", params=where).json()
    assert top["filesystem"] == "manifold-data" and [f["name"] for f in top["folders"]] == [
        "empty", "ephemeral-backup", "models", "models-old"]
    refused = client.delete("/storage/folder", params={**where, "folder": "models/", "files": 1})
    assert refused.status_code == 409 and "Load the list again" in refused.json()["detail"]
    done = client.delete("/storage/folder", params={**where, "folder": "models/", "files": 4})
    assert done.json() == {"deleted": "models/", "files": 4, "size_bytes": 1108}
    newest = client.get("/audit").json()["entries"][0]
    assert (newest["action"], newest["detail"]) == (
        "file_delete", "manifold-data:models/ (4 files, 1108 bytes)")
    # What the page says about the copies of ended machines ends with them.
    assert db.saved_copies()
    client.delete("/storage/folder", params={**where, "folder": "ephemeral-backup/", "files": 1})
    assert not db.saved_copies()


LONG = "models/support/" + "a very long folder name/" * 8 + "ünï.bin"


@pytest.fixture
def real(box):
    for key, data in {"models/support/config.json": b"{}", "models/support/model.bin": b"ab" * 900_000,
                      "models/support/whole.bin": b"x" * 1024, "models/support/nothing": b"", LONG: b"far down",
                      "models/support/empty/": b"", "models/other.bin": b"no"}.items():
        box.put(key, data)
    return box


async def taken(archive) -> bytes:
    return b"".join([piece async for piece in archive.pieces()])


async def test_a_folder_comes_as_one_file(real):
    archive = storage_folders.Archive(real.storage(), "models/support/")
    data = await taken(archive)
    assert archive.name == "support" and len(data) == archive.total
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        there = {m.name: tar.extractfile(m).read() for m in tar}
        assert min(m.mtime for m in tar) > 1_700_000_000
    assert there == {"support/" + key.removeprefix("models/support/"): data
                     for key, data in real.files.items()
                     if key.startswith("models/support/") and not key.endswith("/")}


async def test_a_line_that_breaks_goes_on(real, monkeypatch):
    monkeypatch.setattr("app.storage_transfer.PAUSE_SECONDS", 0.01)
    archive = storage_folders.Archive(real.storage(), "models/support/")
    real.cut_at = 500_000
    data = await taken(archive)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert tar.extractfile("support/model.bin").read() == b"ab" * 900_000


async def test_a_file_that_changes_meanwhile_ends_it(real):
    archive = storage_folders.Archive(real.storage(), "models/support/")
    real.put("models/support/model.bin", b"longer" * 900_000)
    with pytest.raises(StorageError, match="model.bin was changed"):
        await taken(archive)


@pytest.mark.parametrize("folder, why", [
    ("models", "is no folder"), ("", "is no folder"), ("none/", "no files in none/"), ("models/support/empty/", "no files")])
def test_what_does_not_come_as_one_file(real, folder, why):
    with pytest.raises(storage_folders.NotAsOne, match=why):
        storage_folders.Archive(real.storage(), folder)


def test_a_file_larger_than_a_plain_tar_can_say():
    """The old form of a tar file ends at 8 GB, and a model's file can be larger."""
    storage = MockStorage({"m/big.safetensors": 15 * 2**30})
    storage.contents["m/big.safetensors"] = b""
    archive = storage_folders.Archive(storage, "m/")
    [(_, head)] = archive._heads
    with tarfile.open(fileobj=io.BytesIO(head)) as tar:
        big = tar.next()
    assert (big.name, big.size) == ("m/big.safetensors", 15 * 2**30)
    assert archive.total == len(head) + 15 * 2**30 + 1024


def test_one_with_too_many_files(crowded):
    crowded.files["img/one more.png"] = 1
    with pytest.raises(storage_folders.NotAsOne, match="more than 5,000 files"):
        storage_folders.Archive(crowded, "img/")


def test_the_download_over_http(client, mock_storage):
    mock_storage.put("adapters/mine/a.json", b"{}")
    mock_storage.put("adapters/mine/b.bin", b"weights")
    where = {"filesystem": "manifold-data", "folder": "adapters/mine/"}
    asked = client.get("/storage/folder/archive", params={**where, "check": "true"}).json()
    answer = client.get("/storage/folder/archive", params=where)
    assert asked == {"folder": "adapters/mine/", "size_bytes": len(answer.content)}
    assert answer.headers["content-length"] == str(len(answer.content))
    assert "mine.tar" in answer.headers["content-disposition"]
    with tarfile.open(fileobj=io.BytesIO(answer.content)) as tar:
        assert tar.getnames() == ["mine/a.json", "mine/b.bin"]
    newest = client.get("/audit").json()["entries"][0]
    assert (newest["action"], newest["detail"]) == ("file_download", "manifold-data:adapters/mine/")
    # Of what the demo invented nothing can be had, and it says so before it begins.
    invented = client.get("/storage/folder/archive", params={**where, "folder": "models/", "check": "true"})
    assert invented.status_code == 502 and "This is the demo" in invented.json()["detail"]


# -- whose files were saved (Phase 649) ---------------------------------------


def test_the_saved_files_say_whose_they_are(client, mock_storage):
    db = client.app.state.orchestrator.db
    launch = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
                              connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch, lambda_instance_id="i-gone", status="terminated")
    db.set_instance_name("i-gone", "trainer")
    folder = backup_destination("manifold-data", db.get_launch(launch)).split("/")[-2]
    for name in (folder, "2020-01-01-somebody-elses"):
        mock_storage.put(f"ephemeral-backup/{name}/model.pt", b"w")
    seen = client.get("/storage/folder", params={"filesystem": "manifold-data", "folder": "ephemeral-backup/"})
    assert {f["name"]: f.get("machine") for f in seen.json()["folders"]} == {
        folder: "trainer", "2020-01-01-somebody-elses": None}


def test_and_those_of_a_workspace():
    class Db:
        get_launch = staticmethod(lambda launch_id: None)
        get_cluster = staticmethod(lambda cluster_id: {"name": "pair"} if cluster_id == "c1" else None)
    assert (storage_folders.saved_from(Db, "c1"), storage_folders.saved_from(Db, "c2")) == ("pair", None)


def test_in_the_demo_what_was_saved_is_there(tmp_path):
    """Its page says "the files are in ...", and the link led to an empty folder."""
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        launch = client.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data",
            "ssh_key_name": "mock-key", "provider": "lambda", "purpose": "x"}).json()["launch"]["id"]
        row = wait_for_launch_status(client, launch, "active")
        iid = row["lambda_instance_id"]
        until = time.monotonic() + 5
        while client.post(f"/instances/{iid}/sync").status_code != 200:     # not connected yet
            assert time.monotonic() < until
            time.sleep(0.05)
        where = {"filesystem": "manifold-data", "folder": "ephemeral-backup/"}
        [saved] = client.get("/storage/folder", params=where).json()["folders"]
        assert saved["files"] > 0 and saved["machine"]
