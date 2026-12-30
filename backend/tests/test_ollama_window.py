"""Ollama and LM Studio give a model 4,096 tokens on most computers, and Ollama
leaves the oldest messages out of a longer request without a word. A session asks
for the number before it sends anything (Phases 343 and 345), and what is clearly
too long is refused for everybody (Phase 344)."""

import re

import httpx
import pytest

from app.brains import (RAISE_LMSTUDIOS_WINDOW, RAISE_OLLAMAS_WINDOW, BrainRegistry,
                        ExternalBrainClient, LoadedWindow)
from app.client_configs import generate_client_config
from app.config import Settings
from app.gateway_api import anthropic_message
from app.gateway_router import clamped_max_tokens, route_error_from_upstream
from app.model_client import ModelClientError
from tests.harness_support import FakeGateway, Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_runtime import ADMIN, local, repo, runtimes  # noqa: F401


class Ollama(ScriptedModel):
    window: int | None = 4096
    asked = 0

    async def loaded_window(self, model):
        assert model == self.model_id
        self.asked += 1
        return self.window and LoadedWindow(self.window, RAISE_OLLAMAS_WINDOW)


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


async def test_a_window_that_was_guessed_does_not_stop_a_session(
        tmp_path, repo, runtimes):  # noqa: F811
    """A session that an earlier version paused, for a number it had guessed."""
    model = Ollama([Reply(content="One."), Reply(content="Two.")])
    model.window = 65536
    runtime, sid, row = await session(runtimes, tmp_path, repo, model)
    assert row["status"] == "completed"
    runtime.db.update_harness_session(sid, context_window=50,
                                      context_window_source="observed_truncation")
    await runtime.send_message(sid, "go on", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["context_window"]) == ("completed", 65536)
    assert [t["role"] for t in runtime.db.list_harness_turns(sid)].count("compaction") == 0


async def test_a_larger_model_that_takes_a_turn_is_not_the_sessions_model(
        tmp_path, repo, runtimes, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.harness.escalation.peek_turn_tier",
                        lambda db, sid, ref: ("deep-model", "deep", "asked", None))
    model = Ollama([Reply(content="Done.")])
    _, _, row = await session(runtimes, tmp_path, repo, model)
    assert model.asked == 0 and len(model.payloads) == 1
    assert row["context_window_source"] == "config_default"


@pytest.mark.parametrize("kind, window, cap, expected", [
    ("local", None, None, (None, "config_default")),        # llama-server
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

    assert (await brain(ollama).loaded_window("qwen3:8b")).tokens == 4096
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


async def test_a_name_without_a_tag_is_the_latest_one():
    def ollama(request):
        assert request.method == "GET"      # it is loaded, under its full name
        return httpx.Response(200, json={"models": [
            {"name": "llama3.1:latest", "context_length": 4096}]})
    assert (await brain(ollama).loaded_window("llama3.1")).tokens == 4096


LMSTUDIO = {"models": [
    {"key": "qwen/qwen3-8b", "loaded_instances": [], "max_context_length": 40960},
    {"key": "google/gemma-4-26b-a4b", "max_context_length": 262144, "loaded_instances": [
        {"id": "my-gemma", "config": {"context_length": 4096}}]}]}


@pytest.mark.parametrize("model, tokens", [
    ("google/gemma-4-26b-a4b", 4096), ("my-gemma", 4096),
    ("qwen/qwen3-8b", None)])           # not loaded: what the model can is not what it gets
async def test_lm_studio_says_it_in_its_own_list(model, tokens):
    seen = []

    def lmstudio(request):
        seen.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=LMSTUDIO)
        return httpx.Response(200, json={"error": "Unexpected endpoint or method."})

    client = brain(lmstudio)
    for _ in range(2):
        assert await client.loaded_window(model) == (
            tokens and LoadedWindow(tokens, RAISE_LMSTUDIOS_WINDOW))
    # It writes an error into its log for a path it does not know: once only.
    assert seen == ["/api/ps", "/api/v1/models", "/api/v1/models"]


async def test_the_list_of_models_shows_what_is_loaded_and_loads_nothing(monkeypatch):
    def ollama(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"models": [
            {"name": "llama3.1:latest", "context_length": 4096}]})

    async def models(url):
        return ["llama3.1:latest", "qwen3:8b"] if "11434" in url else None

    registry = BrainRegistry(Settings(), None, None, None, http_get=models)
    monkeypatch.setattr(registry, "_external_client", lambda url, api_key: brain(ollama))
    loaded, other = [b for _, b in await registry._all_local_brains(speeds={})]
    assert (loaded.context_length, loaded.raise_context) == (4096, RAISE_OLLAMAS_WINDOW)
    assert (other.context_length, other.raise_context) == (None, None)


@pytest.mark.parametrize("client", ["claude-code", "codex", "opencode", "aider"])
def test_the_command_for_an_agent_names_a_window_that_is_too_small(client):
    def first_note(window, how=None):
        return generate_client_config(client, base_url="http://127.0.0.1:8000", model="m",
                                      context_tokens=window, raise_context=how)["notes"][0]

    said = first_note(4096, RAISE_OLLAMAS_WINDOW)
    assert "only 4,096 tokens" in said and "OLLAMA_CONTEXT_LENGTH=32768" in said
    assert "32,768 or more" in first_note(8192)     # a server on a GPU machine
    for enough in (32768, None):
        assert "tokens there" not in first_note(enough, RAISE_OLLAMAS_WINDOW)


def with_window(window, sent):
    def ollama(request):
        if request.url.path == "/api/ps":
            sent.append("asked")
            return httpx.Response(200, json={"models": [
                {"name": "qwen3:8b", "context_length": window}]})
        sent.append("sent")
        return httpx.Response(200, json={"choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})
    return brain(ollama)


def question(tokens):
    return {"model": "qwen3:8b",
            "messages": [{"role": "user", "content": "x" * int(tokens * 3.5)}]}


@pytest.mark.parametrize("tokens, window, expected", [
    (12000, 4096, ["asked"]),               # Claude Code on most computers
    (12000, 32768, ["asked", "sent"]),
    (5000, 4096, ["asked", "sent"]),        # by an estimate: may well fit
    (500, 4096, ["sent"]),
])
@pytest.mark.parametrize("stream", [True, False])
async def test_what_is_clearly_too_long_is_refused(tokens, window, expected, stream):
    sent = []
    client = with_window(window, sent)

    async def ask():
        if stream:
            return [e async for e in client.chat_stream(0, question(tokens))]
        return await client.chat_completion(0, question(tokens))

    if expected[-1] == "sent":
        await ask()
    else:
        with pytest.raises(ModelClientError) as refused:
            await ask()
        # What a program gets through /v1, in each protocol.
        error = route_error_from_upstream(refused.value)
        assert (error.status, error.code) == (400, "context_length_exceeded")
        said = anthropic_message(error)
        assert said == error.message
        assert re.match(r"prompt is too long: 1200\d tokens > 4096 maximum ", said)
        assert "OLLAMA_CONTEXT_LENGTH=32768" in said
        assert clamped_max_tokens(refused.value, {"max_tokens": 32000}) is None
    assert sent == expected


async def test_an_api_elsewhere_is_never_asked():
    sent = []
    client = with_window(4096, sent)
    client.may_cut = ExternalBrainClient("https://api.example.com/v1", api_key="x").may_cut
    await client.chat_completion(0, question(12000))
    assert sent == ["sent"]


async def test_a_server_that_is_neither_is_left_alone_for_a_while():
    seen, clear = [], [404]

    def vllm(request):
        seen.append(request.url.path)
        return httpx.Response(clear[0], json={"detail": "Not Found"})
    client = brain(vllm)
    both = ["/api/ps", "/api/v1/models"]
    for _ in range(3):
        assert await client.loaded_window("qwen3:8b") is None
    assert seen == both
    client._neither_until = 0.0         # ten minutes later it may be another server
    assert await client.loaded_window("qwen3:8b") is None
    assert seen == both * 2

    # One that is only just starting has not said what it is.
    client, clear[0] = brain(vllm), 503
    seen.clear()
    for _ in range(2):
        assert await client.loaded_windows() == {}
    assert seen == ["/api/ps", "/api/ps"]


async def test_nobody_there():
    def refused(request):
        raise httpx.ConnectError("refused")
    assert await brain(refused).loaded_window("qwen3:8b") is None
