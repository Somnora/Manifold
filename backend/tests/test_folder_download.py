"""A whole folder as one .tar.gz (Phase 166): a real tar in a shell on this
machine, a real SSH connection and a real web server."""

import asyncio
import hashlib
import io
import os
import sys
import tarfile

import httpx
import pytest

from app import connections
from app.sidecar_client import RealSidecarClient, SidecarRefused
from tests.ssh_box import SCRATCH, VOLUME, GpuBox
from tests.test_downloads import connected
from tests.test_files import launch_connected
from tests.test_uploads import MIB, until

RUN = f"{VOLUME}/runs/it's a \"run\" ü"


class FolderBox(GpuBox):
    def __init__(self, root):
        super().__init__(root)
        self.tool("sha256sum", 'exec shasum -a 256 "$@"')     # macOS has it elsewhere
        if sys.platform == "darwin":            # its find has no -readable
            self.tool("find", 'a=(); for x in "$@"; do [ "$x" = -readable ] '
                              '&& a+=(-perm -0400) || a+=("$x"); done; '
                              'exec /usr/bin/find "${a[@]}"')

    def runs(self, command: str) -> bool:
        return super().runs(command) or command.startswith("real=")


@pytest.fixture
async def box(tmp_path, monkeypatch):
    async with connected(FolderBox(tmp_path / "box"), tmp_path, monkeypatch) as box:
        box.path(f"{RUN}/deep").mkdir(parents=True)
        box.model = os.urandom(20 * MIB)
        box.path(f"{RUN}/deep/model.pt").write_bytes(box.model)
        box.path(f"{RUN}/train.log").write_bytes(b"loss 0.1\n" * 1000)
        yield box


def get(box, path=RUN, **params):
    return box.client.get(f"/instances/{box.id}/files/archive",
                          params={"path": path, **params})


def packed(answer) -> dict[str, str]:
    """name -> SHA-256 of what is in it"""
    with tarfile.open(fileobj=io.BytesIO(answer.content)) as archive:
        return {entry.name: hashlib.sha256(archive.extractfile(entry).read()).hexdigest()
                for entry in archive if entry.isfile()}


def told(box) -> list[tuple[str, str]]:
    return [(row["title"], row["body"])
            for row in box.app.state.orchestrator.db.list_notifications()]


def whole(box, top="it's a \"run\" ü") -> dict[str, str]:
    return {f"{top}/deep/model.pt": hashlib.sha256(box.model).hexdigest(),
            f"{top}/train.log": hashlib.sha256(b"loss 0.1\n" * 1000).hexdigest()}


async def test_all_of_a_folder_comes_and_nothing_stays_there(box):
    answer = await get(box)
    assert answer.status_code == 200 and packed(answer) == whole(box)
    assert "filename*=utf-8''it%27s%20a%20%22run%22%20%C3%BC.tar.gz" in \
        answer.headers["content-disposition"]
    assert list(box.path(SCRATCH).rglob("*")) == [] and told(box) == []


async def test_two_downloads_of_one_folder(box):
    """Both wrote to one file on the instance, and the first that was done
    deleted it."""
    both = await asyncio.gather(get(box), get(box))
    assert [packed(answer) for answer in both] == [whole(box)] * 2


async def test_it_comes_as_it_is_made(box):
    """It was packed first, for ten minutes at most: 30 GB, and nothing to see
    until then."""
    box.tool("tar", "printf start; exec sleep 20")
    async with box.client.stream("GET", f"/instances/{box.id}/files/archive",
                                 params={"path": RUN}) as answer:
        assert await anext(answer.aiter_bytes()) == b"start"


async def test_who_goes_away_ends_the_packing(box):
    box.tool("tar", "while true; do printf %65536s; done")
    async with box.client.stream("GET", f"/instances/{box.id}/files/archive",
                                 params={"path": RUN}) as answer:
        await anext(answer.aiter_bytes())
        box.ended = None
    await until(lambda: box.ended is not None)
    assert told(box) == []


async def test_a_link_to_a_folder_is_that_folder(box):
    """An archive with nothing in it but the link looked like the results."""
    box.path(f"{VOLUME}/latest").symlink_to(box.path(RUN))
    assert packed(await get(box, "latest")) == whole(box)


@pytest.mark.parametrize("how", ["asked first", "at once"])
async def test_what_cannot_be_read_is_named_before_anything_comes(box, how):
    box.path(f"{RUN}/deep/root.pt").write_bytes(b"x")
    box.for_root_alone(f"{RUN}/deep/root.pt")
    refused = await get(box, **({"check": True} if how == "asked first" else {}))
    assert refused.status_code == 409
    assert "deep/root.pt cannot be read" in refused.json()["detail"]
    assert box.passed_on < 1000


async def test_asked_first_it_says_yes_or_no_and_packs_nothing(box):
    assert (await get(box, check=True)).json() == {"path": RUN}
    assert (await get(box, "runs/nope", check=True)).status_code == 404
    assert not any("tar" in command for command in box.asked)


async def test_a_broken_link_is_not_the_end_of_the_archive(box):
    box.break_after = 5 * MIB
    with pytest.raises(httpx.RemoteProtocolError):
        await get(box)
    [(title, body)] = told(box)
    assert "broke off" in title and "not complete" in body


async def test_nor_is_a_tar_that_fails(box):
    box.tool("tar", "printf start; echo 'tar: disk error' >&2; exit 2")
    with pytest.raises(httpx.RemoteProtocolError):
        await get(box)
    [(title, body)] = told(box)
    assert "broke off" in title and "tar: disk error" in body


async def test_files_that_changed_meanwhile_are_named(box):
    """A log of a run that goes on. It was refused; the rest is good."""
    box.tool("tar", '/usr/bin/tar "$@"; echo "tar: train.log: file changed as '
                    'we read it" >&2; exit 1')
    assert packed(await get(box)) == whole(box)
    [(title, body)] = told(box)
    assert "changed while they were packed" in title and "train.log" in body


async def test_much_to_complain_about_does_not_stop_it(box):
    box.tool("tar", "for i in {1..60000}; do echo 'tar: a line that nobody has "
                    "to read, sixty bytes long' >&2; done; printf done; exit 1")
    assert (await get(box)).content == b"done"


async def test_a_machine_is_in_use_while_it_packs(box, monkeypatch):
    dispatcher = box.app.state.dispatcher
    now = [1000.0]
    monkeypatch.setattr(dispatcher, "_clock", lambda: now[0])
    limit = dispatcher.settings.idle.timeout_seconds
    box.tool("tar", "for i in 1 2 3 4 5; do printf $i; sleep 0.1; done")
    async with box.client.stream("GET", f"/instances/{box.id}/files/archive",
                                 params={"path": RUN}) as answer:
        async for _piece in answer.aiter_bytes():
            now[0] += limit * 0.6
            await dispatcher._check_idle()
    assert now[0] > 1000 + limit * 1.5
    assert box.id in box.app.state.orchestrator.connections


def test_the_demo_has_it_too(client):
    _, instance_id = launch_connected(client)
    files = client.app.state.orchestrator.connections[instance_id].ssh_connection().sftp_files
    files[f"{VOLUME}/outputs/a.txt"] = b"a"
    files[f"{VOLUME}/outputs-2/b.txt"] = b"b"
    url = f"/instances/{instance_id}/files/archive"
    assert packed(client.get(url, params={"path": "outputs"})) == {
        "outputs/a.txt": hashlib.sha256(b"a").hexdigest()}
    assert client.get(url, params={"path": "nope", "check": True}).status_code == 404


# -- what only root may read (Phase 190) ---------------------------------------

@pytest.mark.parametrize("closed", [f"{RUN}/deep/model.pt", f"{RUN}/deep"])
async def test_what_only_root_may_read_is_packed_by_root(box, closed):
    """safetensors gives a model to its owner alone, and a container is root."""
    box.sudo(True)
    box.for_root_alone(closed)
    assert (await get(box, check=True)).json() == {"path": RUN}
    assert packed(await get(box)) == whole(box)
    single = await box.client.get(f"/instances/{box.id}/files/download",
                                  params={"path": f"{RUN}/deep/model.pt"})
    assert single.content == box.model


async def test_a_part_of_a_file_that_only_root_may_read(box):
    box.sudo(True)
    box.for_root_alone(f"{RUN}/deep/model.pt")
    have = hashlib.sha256(box.model[:MIB]).hexdigest()
    ask = {"path": f"{RUN}/deep/model.pt", "offset": MIB, "max_bytes": 5000}
    url = f"/instances/{box.id}/files/download"
    part = await box.client.get(url, params={**ask, "sha256": have})
    assert part.content == box.model[MIB:MIB + 5000]
    assert part.headers["x-file-size"] == str(len(box.model))
    other = await box.client.get(url, params={**ask, "sha256": "0" * 64})
    assert other.status_code == 412


async def test_without_sudo_it_is_said_why_a_file_does_not_come(box):
    box.for_root_alone(f"{RUN}/deep/model.pt")
    answer = await box.client.get(f"/instances/{box.id}/files/download",
                                  params={"path": f"{RUN}/deep/model.pt"})
    assert answer.status_code == 502
    assert "sudo: a password is required" in answer.json()["detail"]


async def test_root_reads_nothing_of_the_system_through_a_link(box):
    """The login user may follow it, and sees what that user may see."""
    box.sudo(True)
    (box.path("/secret") / "deep").mkdir(parents=True)
    box.path("/secret/deep/key").write_bytes(b"x")
    box.for_root_alone("/secret/deep/key")
    box.path(f"{VOLUME}/latest").symlink_to(box.path("/secret"))
    assert (await get(box, "latest")).status_code == 409
    done = await asyncio.create_subprocess_exec(
        sys.executable, "-c", connections._READ, "/etc/hosts", "0", "-1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await done.communicate()
    if sys.platform == "linux":         # a Mac's /etc is a link to /private/etc
        assert out == b"" and b"belongs to the system" in err


async def test_the_file_browser_sees_what_only_root_may_see(box):
    box.sudo(True)
    box.for_root_alone(f"{RUN}/deep")
    where = {"root_name": "persistent", "path": RUN.removeprefix("/lambda/nfs/")}
    size = lambda said: {c["name"]: c["total_bytes"] for c in said["children"]}
    machine = RealSidecarClient(box.app.state.orchestrator.connections[box.id])
    said = await machine.usage(**where)
    assert size(said) == {"deep": len(box.model), "train.log": 9000}
    assert not said["truncated"] and "closed" not in said
    inside = {**where, "path": where["path"] + "/deep"}
    assert [e["name"] for e in (await machine.list_dir(**inside))["entries"]] == ["model.pt"]
    # Without sudo the sizes are not all of it, and a folder that is closed is
    # not an empty one.
    box.sudo(False)
    said = await machine.usage(**where)
    assert size(said) == {"deep": 0, "train.log": 9000} and said["truncated"]
    with pytest.raises(SidecarRefused, match="Permission denied"):
        await machine.list_dir(**inside)
