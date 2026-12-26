"""Requests to the three frontier APIs (Phase 227).

`strict` answers as their pages say they do in December 2026: with an error
400 for what each of them refuses. No key, no network, zero spend."""

import json
from datetime import date

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app import frontier
from app.config import DEFAULT_API_BRAINS, RESOURCE_ROOT, load_settings
from app.frontier import (fit_request, limit_with_thinking, model_of_today,
                          working_window)
from tests.harness_support import build_harness_app
from tests.test_autopilot import wait_run
from tests.test_model_transport import patch_httpx

CLAUDE = "https://api.anthropic.com/v1"
OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"
SIGNATURE = {"google": {"thought_signature": "c2lnbmVkIGJ5IGdlbWluaQ=="}}


def call(name="list_directory", arguments='{"path": "."}', **more):
    return {"id": "call_1", "type": "function",
            "function": {"name": name, "arguments": arguments}, **more}


def why_refused(host: str, body: dict) -> str | None:
    if {"temperature", "top_p"} & body.keys():
        return "temperature is not supported by this model"
    if host == frontier.OPENAI:
        if "max_tokens" in body:
            return "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'."
        if body.get("tools") and body.get("reasoning_effort") != "none":
            return "Function tools with reasoning_effort are not supported"
    for message in body["messages"]:
        calls = message.get("tool_calls") or []
        extra = calls[0].get("extra_content") if calls else None
        if host == frontier.GOOGLE and calls and not (extra or {}).get(
                "google", {}).get("thought_signature"):
            return "Function call is missing a `thought_signature`"
        if host != frontier.GOOGLE and any("extra_content" in c for c in calls):
            return "Unknown parameter: 'messages[1].tool_calls[0].extra_content'"
    return None


class Strict:
    """The three of them. One tool call first, then an answer."""

    def __init__(self, first=None):
        self.bodies: list[dict] = []
        self.refused: list[str] = []
        self.first = first

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        problem = why_refused(request.url.host, body)
        if problem:
            self.refused.append(problem)
            return httpx.Response(400, json={"error": {"message": problem}})
        answered = any(m.get("role") == "tool" for m in body["messages"])
        if body.get("tools") and not answered:
            signed = {"extra_content": SIGNATURE} if request.url.host == frontier.GOOGLE else {}
            message, finish = {"tool_calls": [{**call(**signed), "index": 0}]}, "tool_calls"
        else:
            message, finish = {"content": self.first or "All done."}, "stop"
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [
                {"index": 0, "message": {"role": "assistant", **message},
                 "finish_reason": finish}]})
        chunks = [{"choices": [{"index": 0, "delta": message}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
        return httpx.Response(200, content="".join(
            f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")


# -- the request --------------------------------------------------------------


@pytest.mark.parametrize("brain", DEFAULT_API_BRAINS, ids=lambda b: b.name)
def test_what_we_send_is_what_each_of_them_takes(brain):
    sent = fit_request(brain.base_url, {
        "model": brain.model, "max_tokens": 100, "temperature": 0.0, "top_p": 0.9,
        "tools": [{"type": "function"}], "tool_choice": "auto",
        "messages": [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": "", "tool_calls": [call()]},
                     {"role": "tool", "tool_call_id": "call_1", "content": "x"}]})
    host = httpx.URL(brain.base_url).host
    assert why_refused(host, sent) is None
    limit = "max_completion_tokens" if brain.name == "openai" else "max_tokens"
    assert sent[limit] == 100 and sent["tool_choice"] == "auto"


def test_every_other_address_gets_the_request_as_it_is():
    request = {"model": "gpt-6-luna", "max_tokens": 5, "temperature": 0.7,
               "messages": [{"role": "assistant",
                             "tool_calls": [call(extra_content=SIGNATURE)]}]}
    for address in ("http://127.0.0.1:11434/v1", "https://openrouter.ai/api/v1",
                    "https://api.openai.com.example.org/v1", ""):
        assert fit_request(address, request) is request


def test_an_old_model_keeps_the_temperature_that_was_asked_for():
    for address, model in ((CLAUDE, "claude-sonnet-4-6"), (OPENAI, "gpt-4.1-mini"),
                           (CLAUDE, "claude-haiku-4-5-20251001")):
        sent = fit_request(address, {"model": model, "temperature": 0.2, "messages": []})
        assert sent["temperature"] == 0.2
    for address, model in ((CLAUDE, "claude-opus-4-7"), (CLAUDE, "claude-sonnet-9"),
                           (OPENAI, "gpt-6.3-astra"), (GEMINI, "models/gemini-4-carbon")):
        assert "temperature" not in fit_request(
            address, {"model": model, "temperature": 0.2, "messages": []})


def test_thinking_is_switched_off_only_where_tools_need_it():
    tools = {"tools": [{"type": "function"}], "messages": []}
    assert fit_request(OPENAI, {"model": "gpt-6-luna", **tools})["reasoning_effort"] == "none"
    # gpt-6.2-sol answers "none" with an error; without tools nobody needs it.
    assert "reasoning_effort" not in fit_request(OPENAI, {"model": "gpt-6.2-sol", **tools})
    assert "reasoning_effort" not in fit_request(
        OPENAI, {"model": "gpt-6-luna", "messages": []})


def test_a_signature_goes_back_to_google_as_it_came_and_to_nobody_else():
    reply = {"role": "assistant", "content": "",
             "tool_calls": [call(extra_content=SIGNATURE), call(name="read_file")]}
    request = {"model": "gemini-3.8-flash", "messages": [reply]}
    assert fit_request(GEMINI, request)["messages"] == [reply]
    for address in (CLAUDE, OPENAI):
        [sent] = fit_request(address, request)["messages"]
        assert sent["tool_calls"] == [call(), call(name="read_file")]
    assert reply["tool_calls"][0]["extra_content"] == SIGNATURE      # not changed in place


def test_a_call_without_a_signature_gets_googles_word_for_that():
    reply = {"role": "assistant", "tool_calls": [call(), call(name="read_file")]}
    request = {"model": "gemini-3.8-flash", "messages": [reply, {"role": "user"}]}
    first, second = fit_request(GEMINI, request)["messages"][0]["tool_calls"]
    assert first["extra_content"]["google"]["thought_signature"] == \
        "skip_thought_signature_validator"
    assert "extra_content" not in second
    # The one model that does not sign gets none.
    old = {**request, "model": "gemini-2.5-flash-lite"}
    assert "extra_content" not in fit_request(GEMINI, old)["messages"][0]["tool_calls"][0]


def test_a_short_answer_gets_room_to_think_only_there():
    class Client:
        base_url = CLAUDE

    assert limit_with_thinking(Client(), 2048) == 16384
    Client.base_url = "http://127.0.0.1:1234/v1"
    assert limit_with_thinking(Client(), 2048) == 2048
    assert limit_with_thinking(object(), 2048) == 2048


def test_a_session_works_with_more_than_a_small_model_could_take():
    class Client:
        base_url = OPENAI

    assert working_window(Client(), "gpt-6-luna") == 200_000
    assert working_window(Client(), "gpt-4o") is None               # takes 128,000
    Client.base_url = "http://127.0.0.1:1234/v1"
    assert working_window(Client(), "gpt-6-luna") is None
    assert working_window(object(), "gpt-6-luna") is None


# -- the names ----------------------------------------------------------------


def test_a_model_is_replaced_on_the_day_it_is_gone_and_not_before():
    assert model_of_today("gpt-4o", date(2027, 1, 13)) == "gpt-4o"
    assert model_of_today("gpt-4o", date(2027, 1, 14)) == "gpt-6-luna"
    assert model_of_today("claude-sonnet-4-5", date(2026, 12, 25)) == "claude-sonnet-5-6"
    assert model_of_today("my-own-model", date(2099, 1, 1)) == "my-own-model"


def test_we_start_with_models_that_are_still_there():
    shipped = yaml.safe_load(
        (RESOURCE_ROOT / "config.yaml").read_text(encoding="utf-8"))["hub"]["api_brains"]
    assert [b["model"] for b in shipped] == [b.model for b in DEFAULT_API_BRAINS]
    assert not {b.model for b in DEFAULT_API_BRAINS} & frontier.RETIRED.keys()
    assert {new for _, new in frontier.RETIRED.values()} == {
        b.model for b in DEFAULT_API_BRAINS}


def test_an_old_config_yaml_still_reaches_a_model(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(f"""
hub:
  api_brains:
    - {{ name: claude, base_url: "{CLAUDE}", model: claude-sonnet-4-5,
        api_key_env: ANTHROPIC_API_KEY }}
    - {{ name: mine, base_url: "{CLAUDE}", model: claude-opus-5-6,
        api_key_env: ANTHROPIC_API_KEY }}
""", encoding="utf-8")
    settings = load_settings(path, tmp_path / ".env")
    assert [b.model for b in settings.hub.api_brains] == ["claude-sonnet-5-6", "claude-opus-5-6"]
    assert settings.config_ignored == (
        "hub.api_brains: claude-sonnet-4-5 is no longer offered, so claude-sonnet-5-6 counts",)


# -- the whole way ------------------------------------------------------------


@pytest.mark.parametrize("brain", DEFAULT_API_BRAINS, ids=lambda b: b.name)
def test_an_agent_session_gets_past_its_first_tool_call(tmp_path, monkeypatch, brain):
    monkeypatch.setenv(brain.api_key_env, "made-up")
    strict = Strict()
    patch_httpx(monkeypatch, strict)
    app = build_harness_app(tmp_path, api_token="t0ken")
    app.state.harness.gateway = app.state.gateway
    (tmp_path / "work" / "a.txt").write_text("a", encoding="utf-8")
    with TestClient(app, headers={"Authorization": "Bearer t0ken"}) as client:
        made = client.put("/gateway/aliases", json={"aliases": {
            "best": {"targets": [f"api:{brain.name}"], "allow_paid": True}}})
        assert made.status_code == 200, made.text
        session = client.post("/harness/sessions", json={
            "model": "best", "workspace_kind": "local",
            "workspace_root": str(tmp_path / "work"), "temperature": 0.3,
            "message": "What is in this folder?"})
        assert session.status_code in (200, 201, 202), session.text
        sid = session.json()["id"]
        shown, after = {"status": "running"}, 0
        while shown["status"] == "running":
            shown = client.get(f"/harness/sessions/{sid}/events", params={
                "after": after, "stream": False, "wait_seconds": 5}).json()
            after = shown["next_after"]
        context = client.get(f"/harness/sessions/{sid}").json()["context"]
    assert (context["window"], context["window_source"]) == (200_000, "assumed")
    assert strict.refused == []
    assert len(strict.bodies) == 2, shown
    assert strict.bodies[0]["model"] == brain.model
    replayed = [m for m in strict.bodies[1]["messages"] if m.get("tool_calls")]
    assert len(replayed) == 1
    if brain.name == "gemini":
        assert replayed[0]["tool_calls"][0]["extra_content"] == SIGNATURE


@pytest.mark.parametrize("brain", DEFAULT_API_BRAINS, ids=lambda b: b.name)
def test_autopilot_runs_on_each_of_them(tmp_path, monkeypatch, brain):
    monkeypatch.setenv(brain.api_key_env, "made-up")
    strict = Strict(first='{"action": "done", "args": {"summary": "nothing to do"}}')
    patch_httpx(monkeypatch, strict)
    with TestClient(build_harness_app(tmp_path)) as client:
        started = client.post("/autopilot/runs", json={
            "goal": "Say that there is nothing to do.", "brain": f"api:{brain.name}"})
        assert started.status_code in (200, 201, 202), started.text
        run = wait_run(client, started.json()["run"]["id"])
    assert run["status"] == "succeeded"
    assert strict.refused == [] and strict.bodies
    # 2048 alone would be gone before the model has finished thinking.
    [limit] = [v for k, v in strict.bodies[0].items() if k.startswith("max_")]
    assert limit == 16384
