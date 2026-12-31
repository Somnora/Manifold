"""Phase 600: starting a model by its name on Hugging Face has the program download
it, and neither llama-server nor MLX looks first whether it fits. 801 GB of GLM-5.3
would have filled a disk with 7 GB free, for a Mac that has 8 GB of memory."""

import asyncio
from collections import namedtuple

import pytest

from app import disk, local_runners, localmodels
from app.hf_lookup import parse_model_metadata
from app.local_runners import (LocalRunnerError, LocalRunnerManager, already_here,
                               downloads_folder)

GB = 10 ** 9
Usage = namedtuple("Usage", "total used free")


def gguf(**sizes):
    return parse_model_metadata("org/m-GGUF", {"siblings": [
        {"rfilename": f"m-{quant}.gguf", "size": int(gb * GB)}
        for quant, gb in sizes.items()]}, None)


def mlx(gb):
    return parse_model_metadata("org/m-4bit", {"siblings": [
        {"rfilename": "model.safetensors", "size": int(gb * GB)}]}, {"model_type": "qwen3"})


@pytest.fixture
def start(tmp_path, monkeypatch):
    """start(model, what the Hub says, free GB, …) -> why it was refused, or None."""
    monkeypatch.setattr(local_runners, "for_programs",
                        lambda *_: {"HF_HOME": str(tmp_path / "hf")})
    monkeypatch.setattr(localmodels, "memory_gb", lambda: 16.0)

    async def ask(model, meta, free=100, engine="llamacpp", apple=True, **options):
        monkeypatch.setattr(disk.shutil, "disk_usage",
                            lambda _: Usage(500 * GB, 0, int(free * GB)))
        started = []

        async def spawn(argv):
            started.append(argv)
            raise OSError("this is as far as the test goes")

        async def look_up(_model):
            if callable(meta):
                return await meta()
            return meta
        runners = LocalRunnerManager(
            library_dir_fn=lambda: tmp_path, apple_silicon=True if engine == "mlx" else apple,
            which=lambda name: f"/bin/{name}", spawn_fn=spawn, look_up=look_up)
        with pytest.raises(LocalRunnerError) as refused:
            await runners.start_runner(engine=engine, model=model, **options)
        assert bool(started) is (refused.value.status == 502)
        return None if started else refused.value.message
    return ask


def bring(tmp_path, repo, name, size):
    """A file as both programs keep it: see downloads_folder."""
    path = (tmp_path / "hf" / "hub" / f"models--{repo.replace('/', '--')}"
            / "snapshots" / "abc" / name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.truncate(size)


async def test_a_model_that_would_fill_the_disk_is_not_downloaded(start):
    why = await start("org/m-GGUF", gguf(Q4_K_M=9), free=5)
    assert why == ("org/m-GGUF was not downloaded: 8.4 GB more would have to fit on this "
                   "computer, and 4.2 GB can be used. Free some space, or take a smaller one.")
    assert "can be used" in await start("org/m-4bit", mlx(9), free=5, engine="mlx")
    assert await start("org/m-GGUF", gguf(Q4_K_M=9), free=20) is None


async def test_the_file_that_is_loaded_counts_and_not_the_whole_repo(start):
    repo = gguf(Q4_K_M=9, Q8_0=15, BF16=30)
    assert await start("org/m-GGUF", repo, free=12) is None
    assert "14.0 GB more" in await start("org/m-GGUF:Q8_0", repo, free=12)


async def test_on_a_mac_the_model_has_to_fit_into_its_memory(start):
    why = await start("org/m-GGUF", gguf(Q4_K_M=20), free=400)
    assert "it is 18.6 GB, and this computer has 14.9 GB of memory" in why
    assert "GPU machine" in why
    assert "of memory" in await start("org/m-4bit", mlx(20), free=400, engine="mlx")
    # Elsewhere the graphics card has its own memory, which nobody asked about here,
    # and without the GPU llama.cpp reads the file as it goes.
    assert await start("org/m-GGUF", gguf(Q4_K_M=20), free=400, apple=False) is None
    assert await start("org/m-GGUF", gguf(Q4_K_M=20), free=400, n_gpu_layers=0) is None


async def test_what_is_here_already_starts_on_a_full_disk(start, tmp_path):
    bring(tmp_path, "org/m-GGUF", "m-Q8_0.gguf", 20 * GB)
    assert await start("org/m-GGUF:Q8_0", gguf(Q8_0=20), free=0) is None
    assert await start("org/m-GGUF:Q4_K_M", gguf(Q8_0=20, Q4_K_M=9), free=0)
    # Half of it: only the rest has to fit.
    blobs = tmp_path / "hf" / "hub" / "models--org--m-4bit" / "blobs"
    blobs.mkdir(parents=True)
    with open(blobs / "ab.incomplete", "wb") as handle:
        handle.truncate(6 * GB)
    assert await start("org/m-4bit", mlx(9), free=5, engine="mlx") is None


async def test_without_an_answer_it_starts_as_before(start, monkeypatch):
    async def never():
        await asyncio.sleep(60)
    monkeypatch.setattr(local_runners, "SIZE_SECONDS", 0.01)
    assert await start("org/m-GGUF", never, free=0) is None
    assert await start("org/m-GGUF", gguf(), free=0) is None
    # The program says better what is wrong with these.
    assert await start("org/m-4bit", mlx(9), free=0) is None
    assert await start("org/m-GGUF:Q2_K", gguf(Q4_K_M=9), free=0) is None


async def test_a_file_of_our_own_library_is_not_asked_about(start, tmp_path):
    async def asked():
        raise AssertionError("nothing is downloaded, so nobody has to be asked")
    (tmp_path / "mine.gguf").write_bytes(b"x")
    assert await start("mine.gguf", asked, free=0) is None


def test_the_folder_is_the_one_both_programs_use(tmp_path):
    env = {"LLAMA_CACHE": "/a", "HF_HUB_CACHE": "/b", "HF_HOME": "/c", "XDG_CACHE_HOME": "/d"}
    seen = []
    for name in list(env):
        seen.append([downloads_folder(e, env).as_posix() for e in ("llamacpp", "mlx")])
        del env[name]
    assert seen == [["/a", "/b"], ["/b", "/b"], ["/c/hub", "/c/hub"],
                    ["/d/huggingface/hub", "/d/huggingface/hub"]]
    assert downloads_folder("mlx", {}).parts[-3:] == (".cache", "huggingface", "hub")
    assert already_here(tmp_path / "nothing", "org/m", None) == 0
