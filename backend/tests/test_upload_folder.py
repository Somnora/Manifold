"""upload_file with a folder (Phase 176), over a real SSH connection
(tests/ssh_box.py). It was one call for each file: of 324 uploads in the
owner's records, 271 came in groups of three or more."""

import asyncio
import io
import os
import stat
import subprocess
import sys
import tarfile
import unicodedata

import pytest

import app.mcp_server as mcp_server
from app import uploads
from tests.ssh_box import VOLUME
from tests.test_uploads import (  # noqa: F401 - fixtures
    MIB, audit, backend, box, conn, pieces, sha256, until)

ARCHIVE = ".manifold-upload.tar"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    for name, text in {
            "train.py": "print('hi')\n", "run.sh": "#!/bin/sh\n",
            "src/deep/er/model.py": "x = 1\n", "it's $(touch oops) & more.txt": "q",
            "src/ünï/" + "long" * 40 + ".txt": "a long name", "empty.txt": "",
            ".env": "KEY=1", ".env.local": "KEY=2", ".env.example": "KEY=",
            ".git/HEAD": "ref", "web/node_modules/a/index.js": "x",
            "src/__pycache__/model.pyc": "x"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "run.sh").chmod(0o755)
    (root / "outputs").mkdir()
    (root / "latest").symlink_to("src/deep")
    (root / "keys").symlink_to(tmp_path)
    os.utime(root / "train.py", (1_700_000_000, 1_700_000_000))
    return root


LEFT_OUT = [".env", ".env.local", ".git", "keys", "src/__pycache__",
            "web/node_modules"]


def files_below(root) -> list[str]:
    # A Mac's tar writes an umlaut as two characters.
    return sorted(unicodedata.normalize("NFC", str(p.relative_to(root)))
                  for p in root.rglob("*") if p.is_file() and not p.is_symlink())


# -- the archive -----------------------------------------------------------------


def test_the_archive_is_a_tar_and_starts_anywhere(project, tmp_path):
    (project / "big.bin").write_bytes(os.urandom(3 * MIB + 7))
    folder = mcp_server._Folder(str(project))
    whole = b"".join(folder.blocks())
    assert len(whole) == folder.total
    assert b"".join(mcp_server._Folder(str(project)).blocks()) == whole
    for start in (1, 511, 512, 513, 5000, 2 * MIB, len(whole) - 1025,
                  len(whole) - 1024, len(whole) - 1, len(whole)):
        assert b"".join(folder.blocks(start)) == whole[start:], start

    (tmp_path / "a.tar").write_bytes(whole)
    with tarfile.open(tmp_path / "a.tar") as tar:
        members = {m.name: m for m in tar}
    assert members["run.sh"].mode & 0o111 and not members["train.py"].mode & 0o111
    assert members["train.py"].mtime == 1_700_000_000
    # Nothing in it says who made it.
    assert {(m.uid, m.gid, m.uname, m.gname) for m in members.values()} == {
        (0, 0, "", "")}
    assert sorted(folder.left_out) == LEFT_OUT


def test_the_tar_command_reads_it(project, tmp_path):
    (tmp_path / "a.tar").write_bytes(
        b"".join(mcp_server._Folder(str(project)).blocks()))
    (tmp_path / "out").mkdir()
    subprocess.run(["tar", "-xf", tmp_path / "a.tar", "-C", tmp_path / "out"],
                   check=True)
    there = files_below(tmp_path / "out")
    assert there == [f for f in files_below(project)
                     if not any(f == x or f.startswith(x + "/") for x in LEFT_OUT)]
    assert (tmp_path / "out" / "outputs").is_dir()
    assert os.readlink(tmp_path / "out" / "latest") == "src/deep"


# -- upload_file -----------------------------------------------------------------


async def test_a_folder_is_one_call(box, backend, project):   # noqa: F811
    result = await mcp_server.upload_file(str(project) + "/", "code/")
    there = box.path(f"{VOLUME}/code/proj")
    assert result == {
        "path": f"{VOLUME}/code/proj", "files": 7, "complete": True,
        "bytes": sum(p.stat().st_size for p in there.rglob("*")
                     if p.is_file() and not p.is_symlink()
                     and "latest" not in p.parts),
        "left_out": result["left_out"]}
    assert sorted(result["left_out"]) == LEFT_OUT
    assert (there / "train.py").read_text() == "print('hi')\n"
    assert os.access(there / "run.sh", os.X_OK)
    assert ARCHIVE not in str(files_below(there)), "the archive is left there"
    [line] = audit(backend, "file_upload")
    assert line.startswith("proj -> ") and "/code/proj (" in line


async def test_it_is_merged_into_what_is_there(box, backend, project):   # noqa: F811
    there = box.path(f"{VOLUME}/code")
    (there / "src").mkdir(parents=True)
    (there / "src/results.csv").write_text("made there")
    (there / "train.py").write_text("old")
    result = await mcp_server.upload_file(str(project), "code")
    assert result["path"] == f"{VOLUME}/code"
    assert (there / "src/results.csv").read_text() == "made there"
    assert (there / "train.py").read_text() == "print('hi')\n"
    assert (there / "src/deep/er/model.py").read_text() == "x = 1\n"


async def test_a_folder_there_that_is_a_link_stays_one(box, backend, project):   # noqa: F811
    """Phase 188: Ubuntu's tar writes nothing through such a link."""
    there, disk = box.path(f"{VOLUME}/code"), box.path("/workspace/ephemeral/src")
    disk.mkdir(parents=True)
    there.mkdir(parents=True)
    (there / "src").symlink_to(disk)
    result = await mcp_server.upload_file(str(project), "code")
    assert result["complete"], result
    assert (there / "src").is_symlink()
    assert (disk / "deep/er/model.py").read_text() == "x = 1\n"


# -- the program that unpacks ------------------------------------------------------


def unpack(tmp_path, *members):
    """(exit code, what it said, the folder) for an archive of these."""
    folder = tmp_path / "there"
    folder.mkdir(exist_ok=True)
    part = folder / "a.tar.part"
    with tarfile.open(part, "w") as tar:
        for name, content, *more in members:
            info = tarfile.TarInfo(name)
            info.mode, info.mtime = 0o755, 1_700_000_000
            if content is None:
                info.type, info.linkname = more
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    done = subprocess.run(["bash", "-c", uploads.unpack_line(str(part)).replace(
        "python3", sys.executable, 1)], capture_output=True, text=True, umask=0o022)
    return done.returncode, done.stderr.strip(), folder


def test_files_arrive_with_their_mode_and_time(tmp_path):
    (tmp_path / "there").mkdir()
    (tmp_path / "else").write_text("not to be touched")
    (tmp_path / "there/link.txt").symlink_to(tmp_path / "else")
    code, said, there = unpack(tmp_path, ("a/run.sh", b"#!"), ("link.txt", b"new"),
                               ("empty", None, tarfile.DIRTYPE, ""),
                               ("latest", None, tarfile.SYMTYPE, "a/run.sh"))
    assert (code, said) == (0, "")
    now = (there / "a/run.sh").stat()
    assert (stat.S_IMODE(now.st_mode), now.st_mtime) == (0o755, 1_700_000_000)
    assert (there / "latest").read_text() == "#!" and (there / "empty").is_dir()
    # A file that is a link there is replaced, and what it led to is not.
    assert (there / "link.txt").read_text() == "new" and not (there / "link.txt").is_symlink()
    assert (tmp_path / "else").read_text() == "not to be touched"
    assert sorted(p.name for p in there.iterdir()) == [
        "a", "a.tar.part", "empty", "latest", "link.txt"]


@pytest.mark.parametrize("member", [
    ("/tmp/manifold-out.txt", b"x"), ("../out.txt", b"x"), ("a/../../out.txt", b"x"),
    ("a/../b.txt", b"x"), ("l", None, tarfile.SYMTYPE, "/etc"),
    ("a/l", None, tarfile.SYMTYPE, "../../out"), ("l", None, tarfile.LNKTYPE, "../out"),
    ("pipe", None, tarfile.FIFOTYPE, "")])
def test_nothing_gets_out_of_the_folder(tmp_path, member):
    code, said, there = unpack(tmp_path, member, ("fine.txt", b"y"))
    assert code == 1 and said.startswith(member[0] + ": it"), said
    assert (there / "fine.txt").read_text() == "y", "the rest is unpacked"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["there"]
    assert not list(there.rglob("*.part"))[1:]


def test_nothing_is_written_through_a_link_of_the_archive(tmp_path):
    code, said, there = unpack(
        tmp_path, ("b", None, tarfile.SYMTYPE, "a"), ("b/x.txt", b"x"))
    assert "b:" in said and (there / "b/x.txt").read_text() == "x"
    assert not (there / "b").is_symlink() and not (there / "a").exists()


def test_what_cannot_be_written_is_named_and_the_rest_comes(tmp_path):
    (tmp_path / "there/taken.txt/x").mkdir(parents=True)
    code, said, there = unpack(tmp_path, ("taken.txt", b"x"), ("fine.txt", b"y"))
    assert code == 1 and said == "taken.txt: Is a directory"
    assert (there / "fine.txt").read_text() == "y"
    for i in range(5):
        (there / f"d{i}").mkdir()
    code, said, _ = unpack(tmp_path, *[(f"d{i}", b"x") for i in range(5)])
    assert said.endswith("d2: Is a directory; and 2 more")


def test_an_archive_that_is_cut_short_is_an_error(tmp_path):
    part = tmp_path / "a.tar.part"
    with tarfile.open(part, "w") as tar:
        info = tarfile.TarInfo("a.bin")
        info.size = 5000
        tar.addfile(info, io.BytesIO(bytes(5000)))
    part.write_bytes(part.read_bytes()[:3000])
    done = subprocess.run(["bash", "-c", uploads.unpack_line(str(part)).replace(
        "python3", sys.executable, 1)], capture_output=True, text=True)
    assert done.returncode and "end of data" in done.stderr
    assert os.listdir(tmp_path) == ["a.tar.part"]


async def test_what_was_left_out_can_be_sent_by_its_name(box, backend, project):   # noqa: F811
    await mcp_server.upload_file(str(project / ".git"), "code/")
    assert box.path(f"{VOLUME}/code/.git/HEAD").read_text() == "ref"
    await mcp_server.upload_file(str(project / ".env"), "code/")
    assert box.path(f"{VOLUME}/code/.env").read_text() == "KEY=1"


async def test_a_break_goes_on_where_it_stopped(box, backend, project):   # noqa: F811
    (project / "a.bin").write_bytes(os.urandom(30 * MIB))
    broke = []

    real = mcp_server._Folder.blocks

    def breaks(self, start=0):
        for block in real(self, start):
            yield block
            if self is broke[0] and box.written > 20 * MIB:
                broke[0] = None
                box.break_links()
    source = mcp_server._Folder

    class Watched(source):
        blocks = breaks

        def __init__(self, path):
            super().__init__(path)
            if not broke:
                broke.append(self)
    mcp_server._Folder = Watched
    try:
        result = await mcp_server.upload_file(str(project), "code")
    finally:
        mcp_server._Folder = source
    assert broke == [None] and result.get("complete") is True, result
    there = box.path(f"{VOLUME}/code/a.bin")
    assert there.read_bytes() == (project / "a.bin").read_bytes()
    assert box.written < 45 * MIB, "it began again"


async def test_the_call_that_comes_to_ask_does_not_send_it_again(
        box, backend, project, monkeypatch):   # noqa: F811
    (project / "a.bin").write_bytes(os.urandom(20 * MIB))
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()
    first = await mcp_server.upload_file(str(project), "code/")
    assert first["complete"] is False
    box.may_write.set()
    await until(lambda: not mcp_server._Upload.running)
    sent = box.written

    last = await mcp_server.upload_file(str(project), "code/")
    assert (last["complete"], last["files"]) == (True, 8)
    assert last["detail"].startswith("It was all there ")
    assert box.written == sent
    # Once. A call after that sends the folder as it is now.
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 60.0)
    again = await mcp_server.upload_file(str(project), "code/")
    assert "detail" not in again and box.written > sent


async def test_a_folder_that_changed_since_is_sent(box, backend, project,   # noqa: F811
                                                   monkeypatch):
    (project / "a.bin").write_bytes(os.urandom(20 * MIB))
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()
    await mcp_server.upload_file(str(project), "code/")
    box.may_write.set()
    await until(lambda: not mcp_server._Upload.running)
    (project / "train.py").write_text("new")
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 60.0)
    result = await mcp_server.upload_file(str(project), "code/")
    assert result["complete"] and "detail" not in result
    assert box.path(f"{VOLUME}/code/proj/train.py").read_text() == "new"


@pytest.mark.parametrize("size", [10, 20 * MIB])
async def test_a_disk_that_is_full_is_said_and_nothing_is_lost(
        box, backend, project, size):   # noqa: F811
    (project / "a.bin").write_bytes(os.urandom(size))
    box.unpacking_fails = b"train.py: No space left on device"
    result = await mcp_server.upload_file(str(project), "code")
    assert len(box.unpacked) == 1, "trying again does not make room"
    assert "No space left on device" in result["error"]
    assert "may be old or missing" in result["error"]
    assert audit(backend, "file_upload") == []
    box.unpacking_fails = b""
    sent = box.written
    assert (await mcp_server.upload_file(str(project), "code"))["complete"]
    assert box.written - sent < 14 * MIB, "it began again"
    assert not list(box.path(f"{VOLUME}/code").glob(ARCHIVE + "*"))


async def test_a_folder_can_be_given_up(box, backend, project, monkeypatch):   # noqa: F811
    (project / "a.bin").write_bytes(os.urandom(20 * MIB))
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.2)
    box.may_write.clear()
    await mcp_server.upload_file(str(project), "code")
    part = box.path(f"{VOLUME}/code/{ARCHIVE}.part")
    await until(part.exists)
    stop = asyncio.create_task(
        mcp_server.upload_file(str(project), "code", stop=True))
    await asyncio.sleep(0.2)
    box.may_write.set()
    assert await stop == {"stopped": True}
    assert not part.exists() and box.unpacked == []
    # Whoever thinks better of it sends it from the start.
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 60.0)
    assert (await mcp_server.upload_file(str(project), "code"))["files"] == 8


async def test_what_cannot_be_sent_is_said_before_anything_goes(
        box, backend, tmp_path, monkeypatch):   # noqa: F811
    (tmp_path / "empty").mkdir()
    (tmp_path / "secret/.git").mkdir(parents=True)
    for name in ("empty", "secret"):
        result = await mcp_server.upload_file(str(tmp_path / name))
        assert result["error"].startswith("there is nothing to send in ")
    result = await mcp_server.upload_file(str(tmp_path / "nowhere"))
    assert result == {"error": f"local file not found: {tmp_path / 'nowhere'}"}

    (tmp_path / "some").mkdir()
    for i in range(4):
        (tmp_path / "some" / f"{i}").write_text("x")
    (tmp_path / "some" / "2").chmod(0)
    result = await mcp_server.upload_file(str(tmp_path / "some"))
    assert "cannot read" in result["error"] and "Nothing was sent" in result["error"]
    (tmp_path / "some" / "2").chmod(stat.S_IRUSR)
    os.mkfifo(tmp_path / "pipe")
    result = await mcp_server.upload_file(str(tmp_path / "pipe"))
    assert result["error"].endswith("is neither a file nor a folder")
    monkeypatch.setattr(mcp_server, "FOLDER_FILES", 3)
    result = await mcp_server.upload_file(str(tmp_path / "some"))
    assert "more than 3 files" in result["error"]
    assert box.written == 0


async def test_an_older_app_does_not_look_like_success(box, backend, project,   # noqa: F811
                                                       monkeypatch):
    """It does not know `unpack` and keeps the archive as a file."""
    monkeypatch.setattr(mcp_server._Folder, "params", {})
    result = await mcp_server.upload_file(str(project), "code")
    assert "older than this tool" in result["error"]
    assert f"{VOLUME}/code/{ARCHIVE}" in result["error"]


async def test_a_file_in_the_folders_place(box, backend, project):   # noqa: F811
    box.path(f"{VOLUME}/code").write_text("a file")
    result = await mcp_server.upload_file(str(project), "code")
    assert "error" in result
    assert box.path(f"{VOLUME}/code").read_text() == "a file"


async def test_a_wrong_archive_is_not_unpacked(box, conn):   # noqa: F811
    path = f"{VOLUME}/code/{ARCHIVE}"
    with pytest.raises(uploads.UploadRefused, match="SHA-256 is another one"):
        await uploads.receive(conn, path, pieces(b"x" * 1024), total=1024,
                              sha256=sha256(b"y"), unpack=True)
    assert box.unpacked == []


async def test_the_demo_takes_a_folder(client, project, monkeypatch):
    """Mock mode has no disk to unpack on, and must not fail for that."""
    from tests.test_reconcile import launch_connected
    _, instance_id = launch_connected(client)
    data = b"".join(mcp_server._Folder(str(project)).blocks())
    answer = client.put(f"/instances/{instance_id}/files/upload", content=data, params={
        "path": f"code/{ARCHIVE}", "total": len(data), "unpack": True})
    assert answer.status_code == 200, answer.text
    assert answer.json()["unpacked"] is True
