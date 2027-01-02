"""Phase 674: a model that is started by its name on Hugging Face is downloaded by its
program, which says nothing meanwhile. What has arrived is on the disk, and how much it
will be is known since Phase 600."""

import os
import time

import pytest

from app import disk, local_runners, localmodels
from app.local_runners import LocalRunnerManager
from tests.test_a_model_that_does_not_fit_this_computer import GB, Usage, gguf, mlx
from tests.test_local_engines import FakeProc


@pytest.fixture
def start(tmp_path, monkeypatch):
    """start(model, what the Hub says) -> its manager, and a function that says how far it is."""
    monkeypatch.setattr(local_runners, "for_programs",
                        lambda *_: {"HF_HOME": str(tmp_path / "hf")})
    monkeypatch.setattr(localmodels, "memory_gb", lambda: 64.0)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: Usage(500 * GB, 0, 400 * GB))

    async def begin(model, meta, engine="llamacpp"):
        async def spawn(argv):
            return FakeProc(argv)

        async def look_up(_model):
            return meta
        runners = LocalRunnerManager(
            library_dir_fn=lambda: tmp_path, apple_silicon=True, spawn_fn=spawn,
            which=lambda name: f"/bin/{name}", look_up=look_up)
        await runners.start_runner(engine=engine, model=model)

        async def far():
            await runners.look_at_downloads()
            seen = runners.list_runners()[0]["download"]
            return seen and (seen["bytes_done"], seen["total_bytes"])
        return runners, far
    return begin


@pytest.fixture
def put(tmp_path):
    def write(repo, name, size):
        path = tmp_path / "hf" / "hub" / f"models--{repo.replace('/', '--')}" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.truncate(int(size))
        return path
    return write


async def test_it_says_how_much_has_arrived(start, put):
    runners, far = await start("org/m-GGUF", gguf(Q4_K_M=9, Q8_0=15))
    assert await far() == (0, 9 * GB)
    part = put("org/m-GGUF", "blobs/ab.downloadInProgress", 4 * GB)
    assert await far() == (4 * GB, 9 * GB)
    part.unlink()
    put("org/m-GGUF", "snapshots/abc/m-Q4_K_M.gguf", 9 * GB)
    assert await far() == (9 * GB, 9 * GB)
    await runners.stop_all()


async def test_one_that_is_here_is_not_downloaded(start, put):
    # The Hub's sizes are rounded: a few megabytes less are no download.
    put("org/m-4bit", "snapshots/abc/model.safetensors", 9 * GB - 4e6)
    runners, far = await start("org/m-4bit", mlx(9), engine="mlx")
    assert runners.list_runners()[0]["download"] == {"bytes_done": 9 * GB, "total_bytes": 9 * GB}
    assert await far() == (9 * GB, 9 * GB)
    await runners.stop_all()


async def test_what_an_earlier_try_left_counts_when_it_goes_on_with_it(start, put):
    # huggingface_hub 2.9 never does: such a file has eight letters of its own.
    old = put("org/m-4bit", "blobs/ab.0123abcd.incomplete", 6 * GB)
    os.utime(old, (time.time() - 3600,) * 2)
    runners, far = await start("org/m-4bit", mlx(9), engine="mlx")
    assert await far() == (0, 9 * GB)
    put("org/m-4bit", "blobs/ab.4567abcd.incomplete", 2 * GB)
    assert await far() == (2 * GB, 9 * GB)
    await runners.stop_all()
    # An older one did, and it is never more than all of it.
    for name in ("ab", "cd"):
        put("org/m-4bit", f"blobs/{name}.incomplete", 6 * GB)
    runners, far = await start("org/m-4bit", mlx(9), engine="mlx")
    assert await far() == (9 * GB, 9 * GB)
    await runners.stop_all()


async def test_the_number_does_not_fall_when_one_of_two_files_is_complete(start, put):
    """llama-server links its files only when it has them all. With the real one the
    number fell from 148 to 42 MB in the middle."""
    runners, far = await start("org/m-GGUF", gguf(Q4_K_M=9))
    put("org/m-GGUF", "blobs/eye", 1 * GB)
    put("org/m-GGUF", "blobs/ab.downloadInProgress", 4 * GB)
    assert await far() == (5 * GB, 9 * GB)
    await runners.stop_all()


async def test_nobody_invents_a_number(start, tmp_path):
    # The Hub gave no sizes.
    runners, far = await start("org/m-GGUF", gguf())
    assert await far() is None
    await runners.stop_all()
    # A file of our own library is not downloaded.
    (tmp_path / "mine.gguf").write_bytes(b"x")
    runners, far = await start("mine.gguf", gguf(Q4_K_M=9))
    assert await far() is None
    await runners.stop_all()


def test_the_route_looks_before_it_lists(client, monkeypatch):
    seen = []

    async def look(self):
        seen.append(self)
    monkeypatch.setattr(LocalRunnerManager, "look_at_downloads", look)
    assert client.get("/local-runners").status_code == 200 and len(seen) == 1
