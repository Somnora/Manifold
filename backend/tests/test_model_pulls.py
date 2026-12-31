"""A model pull that says "succeeded" has the right file (Phase 162).

The Hub here is an httpx transport: the app's own requests, redirects and all,
go to it. It answers as huggingface.co did on 2026-12-24.
"""

import asyncio
import hashlib
import re
from types import SimpleNamespace

import httpx
import pytest

from app import disk
from app import localmodels as lm
from app.connections import CommandTimeout
from tests.harness_support import PATIENCE_SECONDS
from tests.test_reconcile import launch_connected

MODEL = bytes(range(256)) * 4000            # about 1 MB
OTHER = bytes(reversed(range(256))) * 4000
HF = {"hf_repo": "org/repo", "hf_filename": "m.gguf"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Machine:
    """A connection whose file comes in pieces, each when it is let go."""

    def __init__(self, data: bytes, pieces: int = 4):
        self.data, self.size = data, len(data) // pieces
        self.go = asyncio.Semaphore(0)
        self.asked: list[int] = []
        self.sums = 0

    async def sftp_read(self, path, *, offset=0, chunk_size=0, or_root=False):
        self.asked.append(offset)
        for at in range(offset, len(self.data), self.size):
            await self.go.acquire()
            yield self.data[at:at + self.size]

    async def run(self, command, *, timeout=None):
        self.sums += 1
        assert command.startswith("head -c ") and command.endswith("| sha256sum")
        return 0, sha(self.data[:int(command.split()[2])]) + "  -\n", ""

    def let(self, pieces: int = 100) -> None:
        for _ in range(pieces):
            self.go.release()


@pytest.fixture
def here(tmp_path):
    """The manager, its library, and a pull from a Machine."""
    manager = lm.PullManager()

    def pull(machine, name="m.gguf", **more):
        return manager.pull_sftp(
            name=name, final=tmp_path / name, conn=machine, remote_path="/r/m.gguf",
            total=len(machine.data), instance_id="i", touch_activity=lambda i: None, **more)

    return SimpleNamespace(
        manager=manager, pull=pull, final=tmp_path / "m.gguf",
        partial=lm.partial_path(tmp_path / "m.gguf"), folder=tmp_path,
        last=lambda: manager.list_pulls()[0])


async def until(true) -> None:
    async with asyncio.timeout(PATIENCE_SECONDS):
        while not true():
            await asyncio.sleep(0.01)


# -- one file, one pull --------------------------------------------------------


@pytest.mark.parametrize("again", ["m.gguf", "M.gguf"])
async def test_a_second_pull_of_a_model_is_refused(here, again):
    """Both wrote to one .partial. The file was damaged, and "succeeded" with
    the right checksum: the page had given up on the first, or was reloaded."""
    machine = Machine(MODEL)
    first = asyncio.create_task(here.pull(machine))
    machine.let(2)
    await until(lambda: here.partial.is_file() and here.partial.stat().st_size == len(MODEL) // 2)
    with pytest.raises(lm.AlreadyPulling, match=here.last()["pull_id"]):
        await here.pull(machine, name=again)
    with pytest.raises(lm.AlreadyPulling):
        here.manager.start_background(
            lm.PullJob(pull_id="p", name=again, source="sftp"), here.pull(machine, name=again))
    assert len(here.manager.list_pulls()) == 1
    machine.let()
    assert (await first)["status"] == "succeeded"
    assert here.final.read_bytes() == MODEL
    assert (await here.pull(machine))["status"] == "succeeded"      # it is free again


@pytest.mark.parametrize("name", ["m.gguf", "M.gguf"])
async def test_a_model_trained_again_does_not_take_the_place_of_the_earlier(here, name):
    """Phase 301. Its machine is long gone, so this was the only copy."""
    one_name = (here.folder / "A").mkdir() or (here.folder / "a").exists()
    (here.folder / "A").rmdir()
    here.final.write_bytes(OTHER)
    machine = Machine(MODEL)
    machine.let()
    done = await here.pull(machine, name=name)
    kept = done["earlier_kept_as"]
    assert (here.folder / name).read_bytes() == MODEL
    if name == "m.gguf" or one_name:
        assert re.fullmatch(name[0] + r"-before-\d{8}-\d{6}\.gguf", kept)
        assert lm.validate_gguf_name(kept) == kept
        assert (here.folder / kept).read_bytes() == OTHER
    else:                                       # Linux: two names, two files
        assert kept is None and here.final.read_bytes() == OTHER


async def test_the_same_model_again_leaves_no_second_copy(here):
    here.final.write_bytes(MODEL)
    machine = Machine(MODEL)
    machine.let()
    assert (await here.pull(machine))["earlier_kept_as"] is None
    assert [p.name for p in here.folder.iterdir()] == ["m.gguf"]


async def test_a_pull_that_fails_leaves_the_model_alone(here):
    here.final.write_bytes(OTHER)
    machine = Machine(MODEL)
    machine.let()
    with pytest.raises(lm.LocalModelError, match="SHA-256 mismatch"):
        await here.pull(machine, expected_sha256=sha(b"another"))
    assert [(p.name, p.read_bytes()) for p in here.folder.iterdir()] == [("m.gguf", OTHER)]


async def test_a_cancelled_pull_writes_nothing_more(here):
    """One that a request waits for was only marked: it went on, and came out
    as "succeeded"."""
    machine = Machine(MODEL)
    first = asyncio.create_task(here.pull(machine))
    machine.let(1)
    await until(lambda: here.partial.is_file() and here.partial.stat().st_size)
    said = await here.manager.cancel_pull(here.last()["pull_id"])
    assert (said["status"], said["error"]) == ("cancelled", lm.CANCELLED)

    # A new one may start at once, while the old one still waits for a piece.
    new = Machine(MODEL)
    new.let()
    assert (await here.pull(new))["resumed_from_bytes"] == len(MODEL) // 4
    machine.let()
    with pytest.raises(lm.PullCancelled):
        await first
    assert here.final.read_bytes() == MODEL and not here.partial.exists()
    assert [p["status"] for p in here.manager.list_pulls()] == ["succeeded", "cancelled"]


# -- going on with the same file -----------------------------------------------


async def test_a_model_made_again_since_is_copied_from_its_start(here):
    """The new file's end was put behind the old one's beginning."""
    here.partial.write_bytes(OTHER[:5000])
    machine = Machine(MODEL)
    machine.let()
    done = await here.pull(machine)
    assert (done["resumed_from_bytes"], machine.asked) == (0, [0])
    assert here.final.read_bytes() == MODEL


async def test_the_same_model_goes_on(here):
    here.partial.write_bytes(MODEL[:5000])
    machine = Machine(MODEL)
    machine.let()
    done = await here.pull(machine)
    assert (done["resumed_from_bytes"], machine.asked, machine.sums) == (5000, [5000], 1)
    assert here.final.read_bytes() == MODEL and done["sha256"] == sha(MODEL)


async def test_what_has_arrived_is_kept_when_it_cannot_be_compared(here):
    here.partial.write_bytes(MODEL[:5000])
    machine = Machine(MODEL)

    async def slow(command, *, timeout=None):
        raise CommandTimeout("no answer after 60 s")

    machine.run = slow
    with pytest.raises(lm.LocalModelError, match="could not compare .*no answer after 60 s"):
        await here.pull(machine)
    assert here.partial.read_bytes() == MODEL[:5000] and machine.asked == []
    assert here.last()["status"] == "failed"


# -- the Hub -------------------------------------------------------------------


class Hub:
    """huggingface.co: a redirect that names the file's size and SHA-256, then
    the file from where it is kept."""

    def __init__(self, data: bytes, sends: bytes | None = None, says=True):
        self.data, self.sends, self.says = data, data if sends is None else sends, says
        self.sent = 0

    def __call__(self, request):
        if request.url.host == "huggingface.co":
            says = {"x-linked-size": str(len(self.data)),
                    "x-linked-etag": f'"{sha(self.data)}"'} if self.says else {}
            return httpx.Response(302, headers={"location": "https://cdn.example/x", **says})
        start = int(request.headers.get("range", "bytes=0-")[6:-1])
        if start >= len(self.sends):
            return httpx.Response(416)

        async def pieces():
            for at in range(start, len(self.sends), 100_000):
                self.sent += 1
                yield self.sends[at:at + 100_000]

        return httpx.Response(206 if start else 200, content=pieces(), headers={
            "content-length": str(len(self.sends) - start),
            "content-range": f"bytes {start}-{len(self.sends) - 1}/{len(self.sends)}"})


@pytest.fixture
def from_hub(here):
    async def pull(hub):
        here.manager.http_transport = httpx.MockTransport(hub)
        return await here.manager.pull_huggingface(name="m.gguf", final=here.final, **HF)
    return pull


@pytest.mark.parametrize("there", [0, 5000, len(MODEL)])
async def test_a_file_from_the_hub(here, from_hub, there):
    if there:
        here.partial.write_bytes(MODEL[:there])
    done = await from_hub(Hub(MODEL))
    assert (done["resumed_from_bytes"], done["total_bytes"]) == (there, len(MODEL))
    assert here.final.read_bytes() == MODEL


async def test_the_hubs_own_checksum_is_compared(here, from_hub):
    """Nobody had looked at it: what arrived was the model, whatever it was."""
    with pytest.raises(lm.LocalModelError, match="SHA-256 mismatch"):
        await from_hub(Hub(MODEL, sends=OTHER))
    assert not here.final.exists() and not here.partial.exists()

    here.partial.write_bytes(OTHER[:5000])                  # of an earlier file
    with pytest.raises(lm.LocalModelError, match="SHA-256 mismatch"):
        await from_hub(Hub(MODEL))
    assert (await from_hub(Hub(MODEL)))["status"] == "succeeded"
    assert here.final.read_bytes() == MODEL


async def test_what_is_longer_than_the_file_is_not_the_file(here, from_hub):
    """The Hub says 416 to it, which was taken for "all of it is here"."""
    here.partial.write_bytes(MODEL + b"more")
    with pytest.raises(lm.LocalModelError, match="longer than the file"):
        await from_hub(Hub(MODEL))
    assert not here.final.exists() and not here.partial.exists()


async def test_an_error_without_words_is_named(here, from_hub):
    def hub(request):
        raise httpx.ReadTimeout("")

    with pytest.raises(httpx.ReadTimeout):
        await from_hub(hub)
    assert here.last()["error"] == "ReadTimeout"


async def test_a_hub_that_names_no_checksum(here, from_hub):
    done = await from_hub(Hub(MODEL, says=False))
    assert (done["total_bytes"], done["sha256"]) == (len(MODEL), sha(MODEL))


# -- Manifold is closed meanwhile (Phase 582) ----------------------------------


async def closed_meanwhile(here, monkeypatch, pull):
    """The first Manifold is gone after some of the file, without a word."""
    task = asyncio.create_task(pull)
    await until(lambda: here.partial.exists() and here.partial.stat().st_size)
    monkeypatch.setattr(lm.PullJob, "stop", lambda *_: None)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    monkeypatch.undo()
    here.manager.__init__()
    assert here.manager.list_pulls() == []
    here.manager.recall(here.folder)
    here.manager.recall(here.folder)                        # the page asks often
    [left] = here.manager.list_pulls()
    assert left["status"] == "unfinished" and left["error"] is None
    assert left["kept_bytes"] == left["bytes_done"] == here.partial.stat().st_size
    assert left["total_bytes"] == len(MODEL) and left["started_at"]
    return left


async def test_one_from_the_hub_is_found_and_goes_on(here, from_hub, monkeypatch):
    class Slow(Hub):
        def __call__(self, request):
            answer = super().__call__(request)
            if request.url.host != "huggingface.co":
                async def some():
                    yield MODEL[:300_000]
                    await asyncio.sleep(60)
                answer = httpx.Response(200, content=some(), headers={
                    "content-length": str(len(MODEL))})
            return answer
    left = await closed_meanwhile(here, monkeypatch, from_hub(Slow(MODEL)))
    assert {k: left[k] for k in HF} == HF and left["instance_id"] is None
    done = await from_hub(Hub(MODEL))
    assert (done["status"], done["resumed_from_bytes"]) == ("succeeded", 300_000)
    here.manager.recall(here.folder)
    assert [p["status"] for p in here.manager.list_pulls()] == ["succeeded"]
    assert [p.name for p in here.folder.iterdir()] == ["m.gguf"]        # no note is left


async def test_one_from_a_machine_is_found_and_goes_on(here, monkeypatch):
    machine = Machine(MODEL)
    machine.let(1)
    left = await closed_meanwhile(here, monkeypatch, here.pull(machine, expected_sha256=sha(MODEL)))
    assert (left["source"], left["instance_id"], left["hf_repo"]) == ("sftp", "i", None)
    # What the file has to be is remembered as well.
    again = Machine(MODEL[:machine.size] + OTHER[machine.size:])
    again.let()
    with pytest.raises(lm.LocalModelError, match="SHA-256 mismatch"):
        await here.pull(again)


async def test_what_arrived_can_be_deleted(here, monkeypatch):
    machine = Machine(MODEL)
    machine.let(1)
    left = await closed_meanwhile(here, monkeypatch, here.pull(machine))
    here.final.write_bytes(OTHER)                           # the model that is here stays
    await here.manager.cancel_pull(left["pull_id"], discard_partial=True, library=here.folder)
    here.manager.recall(here.folder)
    assert here.manager.list_pulls() == []
    assert [p.name for p in here.folder.iterdir()] == ["m.gguf"]


async def test_one_of_an_older_manifold_is_shown_too(here):
    here.partial.write_bytes(MODEL[:5000])
    (here.folder / "my notes.gguf.partial").write_bytes(b"not ours")
    here.manager.recall(here.folder)
    [left] = here.manager.list_pulls()
    assert (left["kept_bytes"], left["source"], left["hf_repo"]) == (5000, None, None)
    here.partial.unlink()                                   # by hand
    here.manager.recall(here.folder)
    assert here.manager.list_pulls() == []


async def test_another_file_of_that_name_begins_at_its_start(here, from_hub):
    """Many repositories have a model.gguf. The rest of one was put behind the
    beginning of the other, and only the checksum at the very end said so."""
    here.partial.write_bytes(OTHER[:5000])
    lm.note_path(here.final).write_text(
        '{"origin": {"hf_repo": "org/other", "hf_filename": "m.gguf"}}', encoding="utf-8")
    done = await from_hub(Hub(MODEL))
    assert (done["status"], done["resumed_from_bytes"]) == ("succeeded", 0)


async def test_a_cancelled_one_says_what_it_kept(here):
    machine = Machine(MODEL)
    machine.let(1)
    job = lm.PullJob(pull_id="p", name="m.gguf", source="sftp")
    here.manager.start_background(job, here.pull(machine, job=job))
    await until(lambda: job.bytes_done)
    assert here.last()["kept_bytes"] is None                # it runs
    await here.manager.cancel_pull("p")
    assert here.last()["kept_bytes"] == machine.size
    here.manager.recall(here.folder)
    assert len(here.manager.list_pulls()) == 1


# -- room ----------------------------------------------------------------------


async def test_a_pull_that_cannot_fit_does_not_start(here, from_hub, monkeypatch):
    """It ran until the disk was full."""
    free = SimpleNamespace(free=disk.KEEP_FREE_BYTES + 500_000)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda folder: free)
    hub, machine = Hub(MODEL), Machine(MODEL)
    for pull in (from_hub(hub), here.pull(machine)):
        with pytest.raises(lm.NoRoom) as said:
            await pull
        assert str(said.value) == (
            "not started: 1000.0 KB more would have to fit on this computer, and 488.3 KB "
            "can be used. Free some space, then start it again.")
        assert here.last()["error"] == str(said.value)
    assert hub.sent == 0 and not here.partial.exists()

    here.partial.write_bytes(MODEL[:600_000])               # the rest does fit
    assert (await from_hub(hub))["status"] == "succeeded"


# -- what the routes answer ----------------------------------------------------


def test_the_route_finds_what_was_left(client, tmp_path):
    library = client.app.state.model_library = tmp_path / "models"
    library.mkdir()
    (library / "m.gguf.partial").write_bytes(MODEL[:5000])
    [left] = client.get("/models/pulls").json()["pulls"]
    assert (left["status"], left["kept_bytes"]) == ("unfinished", 5000)
    client.post(f"/models/pulls/{left['pull_id']}/cancel", json={"discard_partial": True})
    assert client.get("/models/pulls").json()["pulls"] == [] and not any(library.iterdir())


def test_the_routes_say_why(client, tmp_path, monkeypatch):
    client.app.state.model_library = tmp_path
    _, instance_id = launch_connected(client)
    client.app.state.orchestrator.connections[instance_id].ssh_connection().sftp_files[
        "/lambda/nfs/manifold-data/models/m.gguf"] = MODEL
    manager = client.app.state.pull_manager
    manager.http_transport = httpx.MockTransport(Hub(MODEL, sends=OTHER))
    pulls = [{"instance_id": instance_id, "name": "m.gguf"}, HF]
    assert client.post("/models/pull", json=HF).status_code == 502

    with monkeypatch.context() as m:
        m.setattr(disk, "KEEP_FREE_BYTES", 2 ** 62)
        for pull in pulls:
            said = client.post("/models/pull", json=pull)
            assert said.status_code == 507 and said.json()["detail"].startswith("not started: ")

    manager._jobs["pull_x"] = lm.PullJob(pull_id="pull_x", name="m.gguf", source="sftp")
    for pull in pulls:
        for background in (False, True):
            said = client.post("/models/pull", json={**pull, "background": background})
            assert said.status_code == 409 and "(pull_x)" in said.json()["detail"]
