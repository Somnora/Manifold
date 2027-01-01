"""Files come and go on the Storage page while no machine runs (Phase 507).

boto3 is the real one, and tests/s3_box.py answers it over HTTP."""

import asyncio

import pytest
from fastapi.testclient import TestClient

import app.main
from app import storage_transfer
from app.job_files import NotComplete
from app.lambda_api import FilesystemInfo, MockLambdaClient
from app.storage import StorageError
from app.storage_transfer import AlreadyThere, Download, receive
from tests.conftest import make_settings
from tests.s3_box import S3Box

PART = 100


@pytest.fixture
def box(monkeypatch):
    monkeypatch.setattr(storage_transfer, "PART_BYTES", PART)
    monkeypatch.setattr(storage_transfer, "PIECE_BYTES", 64)
    monkeypatch.setattr(storage_transfer, "PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(storage_transfer, "TRIES", 4)
    box = S3Box()
    yield box
    box.close()


@pytest.fixture
def client(box, tmp_path):
    disk = FilesystemInfo(id="fs-1", name="data", mount_point="/lambda/nfs/data",
                          region="us-east-2", is_in_use=False)
    application = app.main.create_app(
        settings=make_settings(tmp_path), lambda_client=MockLambdaClient(filesystems=[disk]),
        storage_factory=lambda _fs: box.storage())
    with TestClient(application) as client:
        yield client


def rows(n: int) -> bytes:
    return bytes(i % 251 for i in range(n))


async def pieces(data: bytes, size: int = 30):
    for at in range(0, len(data), size):
        yield data[at:at + size]


def send(box, data, *, key="datasets/rows.bin", total=None, replace=False, chunks=None):
    asyncio.run(receive(box.storage(), key, chunks or pieces(data),
                        len(data) if total is None else total, replace=replace))


# -- sending -------------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1, PART - 1, PART, PART + 1, 3 * PART, 3 * PART + 7])
def test_a_file_arrives_as_it_is(box, size):
    send(box, rows(size))
    assert box.files == {"datasets/rows.bin": rows(size)} and not box.uploads
    parts = [a for a in box.asked if "partNumber" in a]
    assert len(parts) == (0 if size <= PART else -(-size // PART))


def test_a_huge_file_has_no_more_parts_than_s3_takes(box, monkeypatch):
    monkeypatch.setattr(storage_transfer, "MOST_PARTS", 3)
    send(box, rows(1000))
    assert box.files["datasets/rows.bin"] == rows(1000)
    assert len([a for a in box.asked if "partNumber" in a]) == 3


@pytest.mark.parametrize("size", [50, 250])
def test_a_line_that_is_gone_for_a_moment(box, size):
    async def chunks():
        async for piece in pieces(rows(size)):
            yield piece
            if box.asked:
                box.gone = 2        # and there again at the third try
    send(box, rows(size), chunks=chunks())
    assert box.files["datasets/rows.bin"] == rows(size)


def test_a_line_that_stays_gone(box):
    async def chunks():
        for piece in (rows(PART), rows(PART), rows(PART)):
            yield piece
            box.gone = 1000 if len(box.asked) > 2 else 0
    with pytest.raises(StorageError) as said:
        send(box, rows(3 * PART), chunks=chunks())
    assert said.value.kind == "silent" and not box.files


def test_a_name_that_is_taken_is_not_taken_over(box):
    box.put("datasets/rows.bin", b"mine")
    with pytest.raises(AlreadyThere) as said:
        send(box, rows(250))
    assert said.value.file.size_bytes == 4 and box.files["datasets/rows.bin"] == b"mine"
    send(box, rows(250), replace=True)
    assert box.files["datasets/rows.bin"] == rows(250)


@pytest.mark.parametrize("sent, total", [(250, 300), (250, 200), (50, 60), (50, 40)])
def test_half_a_file_never_has_its_name(box, sent, total):
    box.put("datasets/rows.bin", b"mine")
    with pytest.raises(NotComplete):
        send(box, rows(sent), total=total, replace=True)
    assert box.files["datasets/rows.bin"] == b"mine" and not box.uploads


def test_whoever_leaves_takes_the_parts_along(box):
    class Left(Exception):
        pass

    async def chunks():
        yield rows(PART + 5)
        raise Left
    with pytest.raises(Left):
        send(box, rows(300), chunks=chunks())
    assert not box.files and not box.uploads


@pytest.mark.parametrize("there", [b"", rows(250)])
def test_the_last_answer_is_lost_and_not_the_file(box, there):
    """Asked again, S3 does not know the upload any more: it is done."""
    if there:
        box.put("datasets/rows.bin", there)
    box.lose_the_answer = "POST datasets/rows.bin uploadId"
    send(box, rows(250), replace=True)
    assert box.files["datasets/rows.bin"] == rows(250)
    assert box.versions["datasets/rows.bin"] == (2 if there else 1)


def test_a_file_that_came_out_shorter_is_said(box, monkeypatch):
    put = box.put
    monkeypatch.setattr(box, "put", lambda key, data: put(key, data[:-1]))
    with pytest.raises(StorageError, match="took all 250 bytes, but now it says that "
                                           "datasets/rows.bin has 249"):
        send(box, rows(250))


# -- fetching ------------------------------------------------------------------------


async def fetched(download: Download) -> bytes:
    return b"".join([piece async for piece in download.pieces()])


@pytest.mark.parametrize("size", [0, 1, 64, 1000])
def test_a_file_comes_as_it_is(box, size):
    box.put("a.bin", rows(size))
    assert asyncio.run(fetched(Download(box.storage(), "a.bin"))) == rows(size)


@pytest.mark.parametrize("cut_at", [0, 1, 64, 500, 999])
def test_a_download_goes_on_where_it_broke_off(box, cut_at):
    box.put("a.bin", rows(1000))
    box.cut_at = cut_at
    assert asyncio.run(fetched(Download(box.storage(), "a.bin"))) == rows(1000)
    assert box.asked == ["GET a.bin"] * 2


@pytest.mark.parametrize("other", [rows(1000), rows(900)])
def test_no_file_is_made_of_two(box, other):
    box.put("a.bin", rows(1000))
    box.cut_at = 500
    download = Download(box.storage(), "a.bin")
    box.put("a.bin", other)
    with pytest.raises(StorageError, match="changed while it was read"):
        asyncio.run(fetched(download))


def test_an_address_that_knows_no_ranges(box, monkeypatch):
    """It would send the beginning once more, in the middle of the file."""
    box.put("a.bin", rows(1000))
    box.cut_at = 500
    download = Download(box.storage(), "a.bin")
    monkeypatch.setattr("tests.s3_box.re.fullmatch", lambda *_a: None)
    with pytest.raises(StorageError, match="sent something else"):
        asyncio.run(fetched(download))


# -- the routes ----------------------------------------------------------------------

THERE = "/storage/files/datasets/my%20rows%23%3F1.bin"
KEY = "datasets/my rows#?1.bin"


def put(client, data, **more):
    return client.put(THERE, content=data, params={
        "filesystem": "data", "total": len(data), **more})


def audit(client):
    return [(e["action"], e["detail"]) for e in client.get("/audit").json()["entries"]]


def test_there_and_back(client, box):
    assert put(client, rows(250)).json() == {"filesystem": "data", "key": KEY, "bytes": 250}
    can = client.get(THERE, params={"filesystem": "data", "check": True})
    assert can.json() == {"key": KEY, "size_bytes": 250}
    came = client.get(THERE, params={"filesystem": "data"})
    assert came.content == rows(250)
    assert came.headers["content-length"] == "250"
    assert "filename*=utf-8''my%20rows%23%3F1.bin" in came.headers["content-disposition"]
    assert audit(client)[:2] == [("file_download", f"data:{KEY}"),
                                 ("file_upload", f"data:{KEY} (250 bytes)")]


def test_what_is_there_is_replaced_only_when_asked(client, box):
    box.put(KEY, b"mine")
    said = put(client, rows(9))
    assert said.status_code == 409 and "with 4 bytes from 20" in said.json()["detail"]
    assert put(client, rows(9), replace=True).status_code == 200
    assert box.files[KEY] == rows(9)


@pytest.mark.parametrize("key", ["../x", "a/../../x", "."])
def test_a_place_that_is_none(client, box, key):
    from urllib.parse import quote
    said = client.put(f"/storage/files/{quote(key, safe='')}", content=b"x",
                      params={"filesystem": "data", "total": 1})
    assert said.status_code in (404, 405, 422) and not box.files


def test_what_does_not_work_is_said_and_not_recorded(client, box):
    assert client.get("/storage/files/no.bin", params={"filesystem": "data"}).status_code == 404
    short = client.put(THERE, content=b"abc", params={"filesystem": "data", "total": 5})
    assert short.status_code == 400
    assert short.json()["detail"] == "The file is not on data: 3 of its 5 bytes arrived."
    box.gone = 1000
    silent = put(client, rows(9))
    assert silent.status_code == 504 and "whether the file is there" in silent.json()["detail"]
    assert not [a for a, _ in audit(client) if a.startswith("file_")]


def test_a_large_file_is_never_in_memory_as_a_whole(box):
    """The next bytes are read when a part has got through."""
    read, arrived = 0, []

    async def chunks():
        nonlocal read
        for _ in range(10):
            read += PART
            arrived.append((read, sum(len(p) for u in box.uploads.values() for p in u.values())))
            yield rows(PART)
    send(box, rows(0), total=10 * PART, chunks=chunks())
    assert all(taken - there == PART for taken, there in arrived)


def test_a_viewer_may_list_and_nothing_else():
    from app.auth import ROUTE_ROLES, is_nonce_path
    assert ROUTE_ROLES["GET", "/storage/files"] == "viewer"
    assert ROUTE_ROLES["GET", "/storage/files/{key:path}"] == "operator"
    assert ROUTE_ROLES["PUT", "/storage/files/{key:path}"] == "operator"
    assert is_nonce_path("GET", "/storage/files/a/b.bin")
    assert is_nonce_path("GET", "/storage/folder/archive")
    assert not is_nonce_path("GET", "/storage/folder")
    assert not is_nonce_path("DELETE", "/storage/folder")
    assert not is_nonce_path("GET", "/storage/files")
    assert not is_nonce_path("GET", "/storage/files/")
    assert not is_nonce_path("PUT", "/storage/files/a/b.bin")
    assert not is_nonce_path("DELETE", "/storage/files/a/b.bin")
