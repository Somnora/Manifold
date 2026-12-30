"""An agent that moves the files of one folder one at a time is told that a
folder is one call (Phase 478)."""

import pytest

from app import mcp_server
from tests.test_uploads import backend, box, conn  # noqa: F401


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(mcp_server, "_one_by_one", mcp_server._OneByOne())


def files(folder, *names, size=10):
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x" * size)
    return [str(folder / name) for name in names]


async def test_the_third_file_of_a_folder_says_that_a_folder_is_one_call(
        backend, tmp_path):  # noqa: F811
    paths = files(tmp_path / "work", "a.py", "b.py", "c.py", "d.py")
    sent = [await mcp_server.upload_file(path, "work/")
            for path in paths]
    assert all(answer["complete"] for answer in sent)
    assert ["hint" in answer for answer in sent] == [False, False, True, False]
    assert str(tmp_path / "work") in sent[2]["hint"] and "ONE call" in sent[2]["hint"]

    got = [await mcp_server.download_file(
        f"work/{name}", f"{tmp_path}/back/")
        for name in ("a.py", "b.py", "c.py")]
    assert ["hint" in answer for answer in got] == [False, False, True]
    assert "files of work," in got[2]["hint"]


async def test_one_script_sent_again_and_again_is_no_folder(backend, tmp_path):  # noqa: F811
    [path] = files(tmp_path / "work", "run.sh")
    for _ in range(4):
        assert (await mcp_server.upload_file(
            path, "scripts/run.sh")).keys() == {"path", "bytes", "complete"}


async def test_a_piece_of_a_split_file_is_named_at_once(backend, tmp_path):  # noqa: F811
    paths = files(tmp_path / "cut", "big.tar.aa", "big.tar.ab", "big.tar.ac")
    sent = [await mcp_server.upload_file(path, "sets/")
            for path in paths]
    assert "whole file" in sent[0]["hint"]
    assert not any("hint" in answer for answer in sent[1:])


def test_what_counts_as_a_piece(tmp_path):
    piece = mcp_server._is_a_piece
    assert all(map(piece, files(tmp_path / "a", "xaa", "xab", "p.00", "p.01")))
    # A lone name with such an end, and files that only look like a row.
    assert not any(map(piece, files(tmp_path / "b", "text.aa", "notes.md", "run.sh")))
    first, second = files(tmp_path / "c", "wiki.aa", "wiki.ab")
    (tmp_path / "c" / "wiki.ab").write_bytes(b"x" * 50)
    assert not piece(first) and not piece(second)


def test_only_what_was_moved_lately_counts(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(mcp_server.time, "monotonic", lambda: now[0])
    ask = mcp_server._OneByOne().hint
    for n in range(5):
        assert ask("download_file", "i-1", f"/data/{n}.png") is None
        now[0] += 400
    assert ask("download_file", "i-2", "/data/9.png") is None
