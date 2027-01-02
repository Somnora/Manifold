"""Phase 675: MLX's server lists its model from its first second. With the real one the
model was called ready after 3 seconds and gave its first answer after 60, because it was
still being downloaded. Stopped in the middle, it left gigabytes that nobody uses."""

import asyncio
import fcntl
import os
import time
from types import SimpleNamespace

import httpx
import pytest

from app import local_runners
from app.brains import BrainRegistry
from app.local_runners import LocalRunnerManager, ask_for_a_word
from tests.test_a_model_that_does_not_fit_this_computer import GB, mlx
from tests.test_how_far_a_local_model_is import put  # noqa: F401 - a fixture
from tests.test_local_engines import FakeProc

MODEL = "org/m-4bit"


@pytest.fixture
def server(tmp_path, monkeypatch):
    """An MLX server: .loaded.set() when its model is there, .asked, .ready()."""
    monkeypatch.setattr(local_runners, "for_programs",
                        lambda *_: {"HF_HOME": str(tmp_path / "hf")})
    monkeypatch.setattr(local_runners.localmodels, "memory_gb", lambda: 64.0)
    monkeypatch.setattr(local_runners, "keep_room", lambda *_: None)
    it = SimpleNamespace(loaded=asyncio.Event(), asked=[], refuses=0)

    async def ask(base_url, model):
        it.asked.append((base_url, model))
        if it.refuses:
            it.refuses -= 1
            raise httpx.ConnectError("not listening yet")
        await it.loaded.wait()

    async def spawn(argv):
        it.proc = FakeProc(argv)
        return it.proc

    async def look_up(_model):
        return mlx(9)

    async def lists(_url):
        return [MODEL, "org/another-one-on-this-disk"]
    it.runners = LocalRunnerManager(
        library_dir_fn=lambda: tmp_path, apple_silicon=True, spawn_fn=spawn,
        which=lambda name: f"/bin/{name}", look_up=look_up, ask_first=ask)
    brains = BrainRegistry(SimpleNamespace(hub=SimpleNamespace(local_endpoints=[])),
                           None, None, None, http_get=lists, local_runners=it.runners)

    async def ready():
        return [(b.model, b.ready) for _, b in await brains._all_local_brains(speeds={})]
    it.ready = ready
    return it


async def test_it_is_ready_when_it_has_answered(server):
    runner = await server.runners.start_runner(engine="mlx", model=MODEL)
    await asyncio.sleep(0.01)
    assert await server.ready() == [(MODEL, False)]
    assert server.asked == [(runner["base_url"], MODEL)]
    server.loaded.set()
    await asyncio.sleep(0.01)
    # And it alone: what else is on this disk was not started, nor looked at.
    assert await server.ready() == [(MODEL, True)]
    await server.runners.stop_all()


async def test_it_is_asked_again_until_it_listens(server, monkeypatch):
    server.refuses = 1
    server.loaded.set()
    await server.runners.start_runner(engine="mlx", model=MODEL)
    for _ in range(100):
        if await server.ready() == [(MODEL, True)]:
            break
        await asyncio.sleep(0.02)
    assert len(server.asked) == 2 and await server.ready() == [(MODEL, True)]
    await server.runners.stop_all()


async def test_nobody_waits_for_one_that_was_stopped(server):
    runner = await server.runners.start_runner(engine="mlx", model=MODEL)
    await asyncio.sleep(0.01)
    await server.runners.stop_runner(runner["id"])
    assert server.runners._runners[runner["id"]]._first_task.done()
    assert await server.ready() == []


async def test_llama_server_says_it_by_itself(server):
    await server.runners.start_runner(engine="llamacpp", model="org/m-GGUF")
    assert server.asked == []
    await server.runners.stop_all()


async def test_the_question_is_for_one_word():
    """Against a real server on this computer, in the form that MLX reads."""
    seen = []

    async def answer(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(next(line.split(b":")[1] for line in head.split(b"\r\n")
                        if line.lower().startswith(b"content-length")))
        seen.append((head.split(b" ")[1], await reader.readexactly(size)))
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}")
        await writer.drain()
        writer.close()
    box = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = box.sockets[0].getsockname()[1]
    async with box:
        await ask_for_a_word(f"http://127.0.0.1:{port}/v1", MODEL)
    (path, body), = seen
    assert path == b"/v1/chat/completions" and b'"max_tokens":1' in body.replace(b" ", b"")


async def test_what_a_broken_off_download_left_is_removed(server, put, tmp_path):  # noqa: F811
    old = put(MODEL, "blobs/aa.11111111.incomplete", 1 * GB)
    os.utime(old, (time.time() - 3600,) * 2)
    runner = await server.runners.start_runner(engine="mlx", model=MODEL)
    ours = put(MODEL, "blobs/bb.22222222.incomplete", 5 * GB)
    anothers = put(MODEL, "blobs/cc.33333333.incomplete", 5 * GB)
    goes_on = put(MODEL, "blobs/dd.incomplete", 1 * GB)
    whole = put(MODEL, "blobs/ee", 1 * GB)
    unknown = put(MODEL, "blobs/ff.44444444.incomplete", 1 * GB)
    locks = tmp_path / "hf" / "hub" / ".locks" / "models--org--m-4bit"
    locks.mkdir(parents=True)
    for name in ("aa", "bb", "cc", "dd", "ee"):
        (locks / f"{name}.lock").touch()
    with open(locks / "cc.lock", "rb") as held:     # another program writes this one
        fcntl.flock(held, fcntl.LOCK_EX)
        await server.runners.stop_runner(runner["id"])
    assert not ours.exists()
    assert all(p.exists() for p in (old, anothers, goes_on, whole, unknown))


async def test_also_when_it_ends_by_itself(server, put, tmp_path):  # noqa: F811
    await server.runners.start_runner(engine="mlx", model=MODEL)
    rest = put(MODEL, "blobs/bb.22222222.incomplete", 5 * GB)
    lock = tmp_path / "hf" / "hub" / ".locks" / "models--org--m-4bit" / "bb.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    server.proc.kill()
    for _ in range(100):
        if not rest.exists():
            break
        await asyncio.sleep(0.02)
    assert not rest.exists()
