"""download_file with a folder (Phase 177), over a real SSH connection, with a
real tar and the Python that Manifold sends (tests/ssh_box.py). Of 106
downloads in the owner's records 60 came in groups of three or more."""

import asyncio
import io
import json
import os
import shutil
import stat
import sys
import tarfile
import time

import httpx
import pytest

import app.mcp_server as mcp_server
from app.sidecar_client import RealSidecarClient
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import VOLUME
from tests.test_downloads import connected
from tests.test_folder_download import FolderBox, told
from tests.test_uploads import MIB, until

RUN = f"{VOLUME}/runs/one"
THEN = 1_700_000_000
SMALL = {"config.json": b"{}", "empty.txt": b"", "deep/er/log.txt": b"loss 0.1\n" * 1000,
         "it's $(touch oops) & more\n.txt": b"q", "-rf": b"no option",
         "\u00fcn\u00ef/a b.txt": b"u"}


@pytest.fixture
async def box(tmp_path, monkeypatch):
    async with connected(FolderBox(tmp_path / "box"), tmp_path, monkeypatch,
                         sidecar=RealSidecarClient) as box:
        for name, data in SMALL.items():
            put(box, name, data)
        box.path(f"{RUN}/config.json").chmod(0o755)
        yield box


@pytest.fixture
def here(tmp_path):
    (tmp_path / "here").mkdir()
    return tmp_path / "here" / "one"


def put(box, name: str, data: bytes, at: float = THEN) -> None:
    place = box.path(f"{RUN}/{name}")
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_bytes(data)
    os.utime(place, (at, at))


def fetch(here, path="runs/one", **options):
    return asyncio.create_task(
        mcp_server.download_file(path, str(here), **options))


def files(root) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def packed(box) -> int:
    """How many archives the box made."""
    return sum("--no-recursion" in command for command in box.asked)


def whole(here, contents) -> dict:
    return {"local_path": str(here), "files": len(contents),
            "bytes": sum(map(len, contents.values())), "complete": True}


# -- what comes ---------------------------------------------------------------------


async def test_a_folder_is_one_call(box, here):
    assert await fetch(here) == whole(here, SMALL)
    assert files(here) == SMALL
    assert stat.S_IMODE((here / "config.json").stat().st_mode) == 0o755
    assert (here / "deep/er/log.txt").stat().st_mtime == THEN
    assert packed(box) == 1 and told(box) == []


async def test_the_same_call_later_brings_what_is_new(box, here):
    await fetch(here)
    assert await fetch(here) == whole(here, SMALL)
    assert packed(box) == 1                                  # nothing to send

    put(box, "deep/er/log.txt", b"loss 0.05\n", THEN + 60)
    put(box, "new.json", b"[]", THEN + 60)
    now = {**SMALL, "deep/er/log.txt": b"loss 0.05\n", "new.json": b"[]"}
    box.asked.clear()
    before = (here / "config.json").stat().st_ino
    assert await fetch(here) == whole(here, now)
    assert files(here) == now and packed(box) == 1
    assert (here / "config.json").stat().st_ino == before


async def test_what_was_worked_on_here_stays(box, here):
    (here / "deep").mkdir(parents=True)
    (here / "mine.txt").write_bytes(b"only here")
    (here / "config.json").write_bytes(b"{edited}")
    (here / "empty.txt").write_bytes(b"an old one")
    os.utime(here / "empty.txt", (THEN - 60, THEN - 60))
    result = await fetch(here)
    assert result["kept_newer_here"] == ["config.json"]
    assert result["files"] == len(SMALL) - 1 and result["complete"]
    assert files(here) == {**SMALL, "mine.txt": b"only here",
                           "config.json": b"{edited}"}


@pytest.mark.parametrize("path, local, place", [
    ("runs/one", "/", "one"), ("runs/one/", "/", "one"), ("runs/one", "/new/", "new/one"),
    ("runs/one", "", ""), ("runs/one", "/other", "other")])
async def test_where_it_goes(box, here, path, local, place):
    result = await fetch(str(here.parent) + local, path)
    assert result["local_path"] == str(here.parent / place).rstrip("/")
    assert files(here.parent / place) == SMALL


async def test_a_file_and_its_unfinished_copy(box, here):
    """What is being unpacked had the name `<name>.part`."""
    more = {"a.bin": b"a", "a.bin.part": b"half", "z": b"z"}
    for name, data in more.items():
        put(box, name, data)
    assert await fetch(here) == whole(here, {**SMALL, **more})
    assert files(here) == {**SMALL, **more}


async def test_two_names_of_one_file(box, here):
    os.link(box.path(f"{RUN}/config.json"), box.path(f"{RUN}/z.json"))
    os.link(box.path(f"{RUN}/config.json"), box.path(f"{RUN}/deep/a.json"))
    both = {**SMALL, "z.json": b"{}", "deep/a.json": b"{}"}
    assert await fetch(here) == whole(here, both) and files(here) == both


async def test_names_that_are_one_name_here(box, here, monkeypatch):
    """Phase 299. "Model.pt" and "model.pt" on a Mac: one was written over the
    other, and both counted as here."""
    entries = [("Model.pt", b"one"), ("model.pt", b"other")]
    says(box, [[name, len(data), int(THEN)] for name, data in entries],
         archive_of(*((name, tarfile.REGTYPE, data) for name, data in entries)))
    one_name = (here.parent.parent / "HERE").exists()       # the folder is "here"
    result = await fetch(here)
    if one_name:
        assert files(here) == {"Model.pt": b"one"}
        assert (result["files"], result["same_name_here"]) == (1, ["model.pt"])
        assert "a local_path of its own" in result["detail"]
    else:
        assert files(here) == dict(entries) and "same_name_here" not in result


async def test_links(box, here, tmp_path):
    """As the Hub's cache has them. One that leads out would show another
    file of this computer."""
    box.path(f"{RUN}/latest").symlink_to("deep/er")
    box.path(f"{RUN}/deep/config").symlink_to("../config.json")
    box.path(f"{RUN}/deep/passwd").symlink_to("/etc/passwd")
    box.path(f"{RUN}/up").symlink_to("../../..")
    result = await fetch(here)
    assert result["left_out"] == ["deep/passwd", "up"]
    assert result["files"] == len(SMALL) and files(here) == SMALL
    assert os.readlink(here / "latest") == "deep/er"
    assert (here / "deep/config").read_bytes() == b"{}"
    assert not os.path.lexists(here / "up")
    assert (await fetch(here))["left_out"] == ["deep/passwd", "up"]


async def test_many_files_come_in_several_archives(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "FOLDER_ARCHIVE_FILES", 4)
    assert await fetch(here) == whole(here, SMALL)
    assert files(here) == SMALL and packed(box) == 2


async def test_a_pipe_is_named_and_an_empty_folder_is_no_error(box, here):
    os.mkfifo(box.path(f"{RUN}/deep/pipe"))
    assert (await fetch(here))["left_out"] == ["deep/pipe"]
    box.path(f"{VOLUME}/runs/none").mkdir()
    nothing = await fetch(here.parent / "none", "runs/none")
    assert nothing == whole(here.parent / "none", {})


# -- large files, and links that break ----------------------------------------------


@pytest.fixture
def model(box, monkeypatch):
    monkeypatch.setattr(mcp_server, "FOLDER_ARCHIVE_BYTES", 4 * MIB)
    data = os.urandom(20 * MIB)
    put(box, "ckpt/model.pt", data)
    return data


async def test_a_large_file_goes_on_where_it_stopped(box, here, model):
    box.break_at = 13 * MIB
    now = {**SMALL, "ckpt/model.pt": model}
    assert await fetch(here) == whole(here, now)
    assert files(here) == now and box.sent <= 28 * MIB
    assert (await fetch(here))["complete"] and box.sent <= 28 * MIB


async def test_an_archive_that_breaks_off_comes_again(box, here):
    for i in range(4):
        put(box, f"part{i}.bin", os.urandom(MIB))
    box.break_after = 2 * MIB
    result = await fetch(here)
    assert result["complete"] and result["files"] == len(SMALL) + 4
    assert packed(box) == 2 and len(files(here)) == len(SMALL) + 4
    # It asked again by itself. The bell is for what is not complete.
    assert told(box) == []


async def test_what_has_come_stays_when_the_rest_cannot(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "FOLDER_ARCHIVE_FILES", 4)
    box.tool("tar", 'if [ -e "$HOME/once" ]; then echo "tar: disk error" >&2; '
                    'exit 2; fi; touch "$HOME/once"; exec /usr/bin/tar "$@"')
    result = await fetch(here)
    assert "call again to go on" in result.get("error", ""), result
    assert len(files(here)) == 4
    box.tool("tar", 'exec /usr/bin/tar "$@"')
    assert await fetch(here) == whole(here, SMALL) and files(here) == SMALL


async def test_a_damaged_archive_is_no_archive(box, here):
    box.tool("tar", 'if [ -e "$HOME/once" ]; then exec /usr/bin/tar "$@"; fi; '
                    'touch "$HOME/once"; /usr/bin/tar "$@" | head -c 200')
    assert await fetch(here) == whole(here, SMALL) and files(here) == SMALL


async def test_a_log_that_grows_meanwhile_is_named(box, here):
    log = box.path(f"{RUN}/deep/er/log.txt")
    box.tool("tar", f'/usr/bin/tar "$@"; echo more >> "{log}"')
    result = await fetch(here)
    assert result["changed_meanwhile"] == ["deep/er/log.txt"]
    assert result["files"] == len(SMALL) - 1 and files(here) == SMALL


# -- waiting and stopping -----------------------------------------------------------


async def test_two_calls_at_once_are_one_download(box, here):
    both = await asyncio.gather(fetch(here), fetch(here))
    assert both == [whole(here, SMALL)] * 2 and packed(box) == 1


async def test_it_goes_on_between_two_calls(box, here, model, monkeypatch):
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 12.0)
    box.may_read.clear()
    first = await fetch(here)
    assert first["complete"] is False and "goes on by itself" in first["detail"]
    assert first["total_bytes"] == 20 * MIB + sum(map(len, SMALL.values()))
    assert files(here).keys() >= SMALL.keys()                # they are usable
    box.may_read.set()
    await until((here / "ckpt/model.pt").exists)             # and nobody called
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    assert await fetch(here) == whole(here, {**SMALL, "ckpt/model.pt": model})
    assert box.sent == 20 * MIB and packed(box) == 1


async def test_a_folder_that_takes_long_to_look_through(box, here, monkeypatch):
    """Each call would have begun to look from the start."""
    (box.tools / "wait").touch()
    box.tool("python3", f'for i in {{1..400}}; do [ -e "{box.tools}/wait" ] && '
                        f'sleep 0.05; done; exec {sys.executable} "$@"')
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", 10.3)
    for _call in range(2):
        first = await fetch(here)
        assert first["complete"] is False and "total_bytes" not in first
    assert sum('"ask": "tree"' in command for command in box.asked) == 1
    assert not here.exists()
    monkeypatch.setattr(mcp_server, "CALL_SECONDS", PATIENCE_SECONDS)
    (box.tools / "wait").unlink()
    assert await fetch(here) == whole(here, SMALL)


async def test_it_can_be_stopped(box, here, model):
    box.may_read.clear()
    waits = fetch(here)
    await until((here / "ckpt").exists)
    (here / "ckpt/model.pt.part").write_bytes(model[:MIB])
    stopped = await fetch(here, stop=True)
    assert stopped["stopped"] and str(here) in stopped["detail"]
    assert await waits == {"error": "another call stopped this download"}
    assert not mcp_server._Download.running and files(here) == SMALL
    assert "no download" in (await fetch(here, stop=True))["error"]


async def test_stopping_while_it_unpacks_leaves_nothing_half(box, here, monkeypatch):
    unpack, begun = mcp_server._FolderDownload._unpack, []

    def slowly(self, *args):
        begun.append(True)
        time.sleep(0.3)
        unpack(self, *args)

    monkeypatch.setattr(mcp_server._FolderDownload, "_unpack", slowly)
    waits = fetch(here)
    await until(lambda: begun)
    assert (await fetch(here, stop=True))["stopped"]
    assert "error" in await waits
    assert files(here) == SMALL                              # no thread goes on


# -- what is refused ----------------------------------------------------------------


async def test_what_cannot_be_read_is_named_at_once(box, here):
    box.for_root_alone(f"{RUN}/deep/er/log.txt")
    result = await fetch(here)
    assert "deep/er/log.txt cannot be read" in result["error"]
    assert packed(box) == 0 and not here.exists()


async def test_a_volume_that_is_not_there_is_no_empty_folder(box, here):
    box.mounted = False
    assert "not the volume" in (await fetch(here))["error"]
    assert not here.exists()


async def test_no_room_is_said_first(box, here, monkeypatch):
    usage = shutil.disk_usage(here.parent)
    monkeypatch.setattr(mcp_server.shutil, "disk_usage", lambda path: usage._replace(
        free=mcp_server.KEEP_FREE_BYTES + 100))
    assert "does not fit" in (await fetch(here))["error"]
    assert packed(box) == 0 and files(here) == {}


async def test_a_file_needs_no_answer_about_folders(box, here):
    box.tool("python3", "exit 1")
    assert (await fetch(here.parent / "c.json", "runs/one/config.json"))["complete"]
    result = await fetch(here)
    assert "no usable answer" in result["error"] and not here.exists()


async def test_an_app_that_does_not_know_folders(box, here, monkeypatch):
    seen = []

    def old(request):
        seen.append(request.url.path)
        return httpx.Response(404, json={"detail": "Not Found"})

    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        base_url="http://old", transport=httpx.MockTransport(old)))
    assert "Not Found" in (await fetch(here, instance_id=box.id))["error"]
    assert any(path.endswith("/files/download") for path in seen)


# The machine is a rented one, and says what it wants.


def says(box, listed: list, archive: bytes = b"") -> None:
    answer = json.dumps({"answer": {"files": listed, "links": ["../l", "in"],
                                    "left_out": []}})
    (box.tools / "answer").write_text(answer)
    (box.tools / "archive").write_bytes(archive)
    box.tool("python3", f'case "$2" in *--no-recursion*) cat "{box.tools}/archive";; '
                        f'*) cat "{box.tools}/answer";; esac')


def archive_of(*entries) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, kind, content in entries:
            entry = tarfile.TarInfo(name)
            entry.type, entry.mtime = kind, THEN
            if kind == tarfile.REGTYPE:
                entry.size = len(content)
                tar.addfile(entry, io.BytesIO(content))
            else:
                entry.linkname = content
                tar.addfile(entry)
    return out.getvalue()


async def test_no_name_leads_out_of_the_folder(box, here, monkeypatch):
    monkeypatch.setattr(mcp_server, "FOLDER_ARCHIVE_BYTES", 100)
    outside = here.parent / "outside"
    outside.mkdir()
    here.mkdir()
    (here / "way").symlink_to(outside)
    bad = ["../evil", str(outside / "evil"), "a/../../evil", "way/evil", "..", "a/.."]
    says(box, [[name, size, THEN] for name in bad for size in (4, 4000)]
         + [["good", 4, THEN]],
         archive_of(*[(name, tarfile.REGTYPE, b"evil") for name in bad],
                    ("good", tarfile.REGTYPE, b"good")))
    result = await fetch(here)
    assert result["files"] == 1 and set(bad) == set(result["left_out"])
    assert os.listdir(outside) == [] and files(here) == {"good": b"good"}
    assert sorted(os.listdir(here.parent)) == ["one", "outside"]


async def test_an_archive_with_other_things_in_it(box, here):
    """A link and then a file through it; and what nobody asked for."""
    outside = here.parent / "outside"
    outside.mkdir()
    here.mkdir()
    (here / "mine.txt").write_bytes(b"mine")
    says(box, [["in/evil", 4, THEN], ["hard", 4, THEN], ["dev", 4, THEN],
               ["good", 4, THEN]],
         archive_of(("in", tarfile.SYMTYPE, str(outside)),
                    ("in/evil", tarfile.REGTYPE, b"evil"),
                    ("hard", tarfile.LNKTYPE, "../outside/x"),
                    ("dev", tarfile.CHRTYPE, ""),
                    ("mine.txt", tarfile.REGTYPE, b"evil"),
                    ("good", tarfile.REGTYPE, b"good")))
    result = await fetch(here)
    # The link was refused, so `in` is a folder like any other.
    assert os.listdir(outside) == [] and not (here / "in").is_symlink()
    assert files(here) == {"mine.txt": b"mine", "good": b"good", "in/evil": b"evil"}
    assert set(result["left_out"]) == {"in", "hard", "dev"}
    assert result["files"] == 2 and "changed_meanwhile" not in result


@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/../../x", "a//b", "..",
                                  ".", "a\0b", ""])
async def test_the_route_packs_only_what_is_in_the_folder(box, name):
    refused = await box.client.post(f"/instances/{box.id}/files/archive",
                                    json={"path": RUN, "names": ["config.json", name]})
    assert refused.status_code == 400 and packed(box) == 0


@pytest.mark.parametrize("closed", ["deep/er/log.txt", "deep/er"])
async def test_what_only_root_may_read_comes_too(box, here, closed):
    """The model of a container that runs as root (Phase 190)."""
    box.sudo(True)
    box.for_root_alone(f"{RUN}/{closed}")
    assert await fetch(here) == whole(here, SMALL)
    assert files(here) == SMALL
