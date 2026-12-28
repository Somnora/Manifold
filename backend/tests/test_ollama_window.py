"""Ollama gives a model 4,096 tokens on most computers and leaves the oldest
messages out of a longer request without a word (Phase 343). A session asks it
for the number before it sends anything."""

import httpx
import pytest

from app.brains import ExternalBrainClient
from tests.harness_support import FakeGateway, Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_runtime import ADMIN, local, repo, runtimes  # noqa: F401


class Ollama(ScriptedModel):
    window: int | None = 4096
    asked = 0

    async def loaded_window(self, model):
        assert model == self.model_id
        self.asked += 1
        return self.window


async def session(runtimes, tmp_path, repo, model, *, kind="local", **more):  # noqa: F811
    runtime = runtimes(tmp_path, model, gateway=FakeGateway(model, kind=kind))
    view = await runtime.create_session({"model": "m", **local(repo), **more}, **ADMIN)
    await runtime.send_message(view["id"], "go", **ADMIN)
    return runtime, view["id"], await wait_run_end(runtime, view["id"])


async def test_what_ollama_would_cut_is_not_sent(tmp_path, repo, runtimes):  # noqa: F811
    model = Ollama([Reply(content="Done.")])
    model.window = 1000
    runtime, sid, row = await session(runtimes, tmp_path, repo, model)
    assert (row["status"], row["status_reason"]) == ("paused", "context_exhausted")
    assert model.payloads == []
    assert (row["context_window"], row["context_window_source"]) == (1000, "server")
    assert row["last_error"].startswith("The model reads at most 1,000 tokens")
    assert "OLLAMA_CONTEXT_LENGTH=32768" in row["last_error"]

    # Resumed with nothing changed there: the same, with the way out again.
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status_reason"] == "context_exhausted" and model.payloads == []
    assert "OLLAMA_CONTEXT_LENGTH=32768" in row["last_error"]

    # Raised in Ollama's settings: the same session goes on.
    model.window = 65536
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["context_window"]) == ("completed", 65536)
    assert model.asked == 3 and len(model.payloads) == 1


async def test_ollama_is_asked_once_in_a_run(tmp_path, repo, runtimes):  # noqa: F811
    model = Ollama([Reply(tool_calls=[call("read_file", {"path": "README.md"})]),
                    Reply(content="Done.")])
    model.window = 65536
    _, _, row = await session(runtimes, tmp_path, repo, model)
    assert row["status"] == "completed" and row["context_window"] == 65536
    assert model.asked == 1 and len(model.payloads) == 2


@pytest.mark.parametrize("kind, window, cap, expected", [
    ("local", None, None, (None, "config_default")),        # LM Studio, llama-server
    ("instance", 1000, None, (None, "config_default")),     # not on this computer
    ("local", 65536, 20000, (20000, "request")),            # what somebody chose stays
])
async def test_other_windows_stay_as_they_are(
        tmp_path, repo, runtimes, kind, window, cap, expected):  # noqa: F811
    model = Ollama([Reply(content="Done.")])
    model.window = window
    more = {"context_window": cap} if cap else {}
    _, _, row = await session(runtimes, tmp_path, repo, model, kind=kind, **more)
    assert row["status"] == "completed"
    assert (row["context_window"], row["context_window_source"]) == expected


def brain(answer):
    client = ExternalBrainClient("http://127.0.0.1:11434/v1")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return client


async def test_a_model_that_is_not_loaded_is_loaded_to_ask():
    seen = []

    def ollama(request):
        seen.append(f"{request.method} {request.url.path}")
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        there = [{"name": "qwen3:8b", "context_length": 4096}] if len(seen) > 1 else []
        return httpx.Response(200, json={"models": there})

    assert await brain(ollama).loaded_window("qwen3:8b") == 4096
    assert seen == ["GET /api/ps", "POST /api/generate", "GET /api/ps"]


@pytest.mark.parametrize("answer", [
    httpx.Response(404, text="Not Found"), httpx.Response(200, text="<html>"),
    httpx.Response(200, json={"error": "Unexpected endpoint"}),
    httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})])
async def test_an_engine_that_does_not_say_is_not_guessed(answer):
    def engine(request):
        assert request.method == "GET"      # nothing is loaded on another engine
        return answer
    assert await brain(engine).loaded_window("qwen3:8b") is None


async def test_nobody_there():
    def refused(request):
        raise httpx.ConnectError("refused")
    assert await brain(refused).loaded_window("qwen3:8b") is None
