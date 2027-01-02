"""llama-server on this computer is told that a model gives embeddings (Phase 399)."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest

from app.brains import BrainRegistry
from app.local_runners import LocalRunnerManager, build_llamacpp_argv, gives_embeddings
from app.localmodels import gguf_facts
from tests.test_local_engines import FakeProc


def text(said: str) -> bytes:
    return struct.pack("<Q", len(said)) + said.encode()


def gguf(*facts, start=b"GGUF") -> bytes:
    """A GGUF header: strings, numbers (u32) and lists of numbers."""
    out = start + struct.pack("<IQQ", 3, 0, len(facts))
    for key, value in facts:
        out += text(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
        else:
            out += struct.pack("<II", 4, value)
    return out


def model(kind, way=None, *more) -> bytes:
    return gguf(("general.architecture", kind), ("general.sizes", [1, 2, 3]),
                (f"{kind}.context_length", 2048), *more,
                *([(f"{kind}.pooling_type", way)] if way is not None else []),
                ("tokenizer.ggml.model", "gpt2"), ("after.the.words", 1))


def test_what_the_file_says(tmp_path):
    (tmp_path / "m.gguf").write_bytes(model("nomic-bert", 1))
    assert gguf_facts(tmp_path / "m.gguf") == {
        "general.architecture": "nomic-bert", "nomic-bert.context_length": 2048,
        "nomic-bert.pooling_type": 1}


@pytest.mark.parametrize("content", [
    b"", b"GGUF", b"GGUF-DATA", b"not a model at all, but long enough to be read as one",
    model("bert", 1)[:60], gguf(("general.architecture", "bert"), start=b"GGML"),
    b"GGUF" + struct.pack("<IQQ", 3, 0, 2**60) + b"\xff" * 64])
def test_a_file_that_is_none(tmp_path, content):
    (tmp_path / "m.gguf").write_bytes(content)
    assert "bert.pooling_type" not in gguf_facts(tmp_path / "m.gguf")
    assert gives_embeddings("m.gguf", tmp_path) is False
    assert gguf_facts(tmp_path / "missing.gguf") == {}


@pytest.mark.parametrize("kind, way, expected", [
    ("nomic-bert", 1, True), ("bert", 2, True), ("qwen3", 3, True),     # Qwen3-Embedding
    ("qwen3", None, False), ("llama", 0, False), ("bert", 4, False)])   # 4: a reranker
def test_the_file_decides(tmp_path, kind, way, expected):
    (tmp_path / "m.gguf").write_bytes(model(kind, way))
    assert gives_embeddings("m.gguf", tmp_path) is expected
    argv, _ = build_llamacpp_argv(["llama-server"], model="m.gguf", library_dir=tmp_path,
                                  port=18111, ctx_size=8192, parallel=4)
    assert ("--embeddings" in argv) is expected
    if expected:
        assert argv[-4:] == ["--batch-size", "2048", "--ubatch-size", "2048"]


@pytest.mark.parametrize("name, asked, window, embeddings", [
    ("chat.gguf", {}, 2048, False),                 # made for 2,048 tokens
    ("chat.gguf", {"ctx_size": 4096, "parallel": 4}, 1024, False),
    ("bge.gguf", {}, 2048, True),
    ("unread.gguf", {}, 32768, False),
    ("org/chat-GGUF", {}, 32768, False),            # nobody knows before it is here
    ("org/embed-GGUF", {}, 4096, True)])
async def test_the_window_is_what_the_model_takes(tmp_path, name, asked, window, embeddings):
    (tmp_path / "chat.gguf").write_bytes(model("llama"))
    (tmp_path / "bge.gguf").write_bytes(model("bert", 2))
    (tmp_path / "unread.gguf").write_bytes(b"GGUF-DATA")
    runners = LocalRunnerManager(library_dir_fn=lambda: tmp_path)
    runners._which = lambda program: f"/fake/{program}"

    async def spawn(argv):
        return FakeProc(argv)

    runners._spawn = spawn
    made = await runners.start_runner(engine="llamacpp", model=name, **asked)
    assert made["context_length"] == window
    seen, = runners.running_endpoints()
    assert (seen["context_length"], seen["embeddings"]) == (window, embeddings)

    async def lists(url):
        return [name]

    brains = BrainRegistry(SimpleNamespace(hub=SimpleNamespace(local_endpoints=[])), None, None,
                           None, http_get=lists, local_runners=runners)
    (_, brain), = await brains._all_local_brains(speeds={})
    assert brain.context_length == window
    assert ("embeddings only" in brain.label) is embeddings
    assert brain.gives_embeddings is (True if embeddings else None)
    await runners.stop_all()


@pytest.mark.parametrize("repo, expected", [
    ("nomic-ai/nomic-embed-text-v1.5-GGUF:Q4_K_M", True),
    ("Qwen/Qwen3-Embedding-0.6B-GGUF", True),
    ("Qwen/Qwen3-8B-GGUF:Q4_K_M", False),
    ("o/Qwen3-Reranker-with-embeddings-GGUF", False)])
def test_of_a_repo_only_the_name_is_known(tmp_path, repo, expected):
    argv, _ = build_llamacpp_argv(["llama-server"], model=repo, library_dir=tmp_path, port=18111)
    assert ("--embeddings" in argv) is expected
    # 32,768 tokens in one piece would take gigabytes.
    assert not expected or argv[-1] == "4096"
