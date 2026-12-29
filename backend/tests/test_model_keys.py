"""The keys of Hugging Face and of the frontier APIs are saved under Settings (Phase 449).

Three pages and an error said "add a key in Settings", and Settings had no place for
one. In the app that meant a hidden .env file and a restart."""

import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main, model_keys
from app.auth import ROUTE_ROLES
from app.config import ApiBrain, HubSettings
from tests.conftest import make_settings
from tests.test_settings import make_unconfigured_app

KEY = "hf_s3cr3ts3cr3t"
NAMES = ("HF_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")


@pytest.fixture
def says(monkeypatch):
    """What the service answers next, and what it was asked."""
    class Says:
        answer, asked = (200, {}), []

    says = Says()
    says.asked = []

    async def get(url, headers):
        says.asked.append((url, headers))
        if isinstance(says.answer, Exception):
            raise says.answer
        return says.answer
    monkeypatch.setattr(model_keys, "_get", get)
    return says


@pytest.fixture
def client(tmp_path, monkeypatch, says):
    monkeypatch.setattr(main, "STARTED_WITH", {})
    for name in NAMES:
        monkeypatch.setenv(name, "")
    with TestClient(make_unconfigured_app(tmp_path)) as client:
        client.env = tmp_path / ".env"
        yield client


def save(client, name, key=KEY):
    return client.post("/settings/model-key", json={"name": name, "key": key})


def configured(client):
    return [k["name"] for k in client.get("/settings/status").json()["model_keys"]
            if k["configured"]]


def test_a_hugging_face_token_counts_at_once_and_after_a_restart(client, says):
    assert configured(client) == []
    said = save(client, "HF_TOKEN", f" {KEY}\n")
    assert said.json() == {"saved": True, "works": True, "note": ""}
    assert says.asked == [("https://huggingface.co/api/whoami-v2",
                           {"Authorization": f"Bearer {KEY}"})]
    state = client.app.state
    assert state.dispatcher.settings.hf_token == KEY == state.orchestrator.settings.hf_token
    assert client.env.read_text(encoding="utf-8") == f"HF_TOKEN={KEY}\n"
    assert configured(client) == ["HF_TOKEN"]

    assert client.delete("/settings/model-key/HF_TOKEN").json() == {"removed": "HF_TOKEN"}
    assert state.dispatcher.settings.hf_token == "" and configured(client) == []
    assert KEY not in client.env.read_text(encoding="utf-8")


@pytest.mark.parametrize("name, ref, asked", [
    ("ANTHROPIC_API_KEY", "api:claude",
     ("https://api.anthropic.com/v1/models",
      {"x-api-key": KEY, "anthropic-version": "2023-06-01"})),
    ("OPENAI_API_KEY", "api:openai",
     ("https://api.openai.com/v1/models", {"Authorization": f"Bearer {KEY}"})),
    ("GEMINI_API_KEY", "api:gemini",
     ("https://generativelanguage.googleapis.com/v1beta/openai/models",
      {"Authorization": f"Bearer {KEY}"}))])
def test_an_api_key_brings_its_model(client, says, name, ref, asked):
    def offered():
        return [b["ref"] for b in client.get("/brains").json()["brains"]
                if b["ref"].startswith("api:")]
    assert offered() == []
    assert save(client, name).status_code == 200 and says.asked == [asked]
    assert offered() == [ref]
    # Sessions and other programs reach it through an alias, once that is allowed.
    [its] = [k for k in client.get("/settings/status").json()["model_keys"] if k["name"] == name]
    [(brain, model)] = its["models"].items()
    assert ref == f"api:{brain}" and model
    client.put("/gateway/aliases", json={"aliases": {
        brain: {"targets": [ref], "allow_paid": True}}})
    assert client.get("/gateway/aliases").json()["answering"] == [brain]
    assert client.delete(f"/settings/model-key/{name}").status_code == 200
    assert offered() == client.get("/gateway/aliases").json()["answering"] == []


@pytest.mark.parametrize("answer, status, words", [
    ((401, None), 400, "OpenAI does not accept this key (HTTP 401). Nothing was saved."),
    ((400, None), 400, "does not accept this key (HTTP 400)"),
    ((503, None), 502, "OpenAI has a problem of its own (HTTP 503)"),
    (httpx.ConnectError(f"no way, {KEY}"), 502, "OpenAI did not answer (ConnectError)")])
def test_a_key_that_does_not_work_is_not_saved(client, says, answer, status, words):
    says.answer = answer
    said = save(client, "OPENAI_API_KEY")
    assert said.status_code == status and words in said.json()["detail"]
    assert KEY not in said.text
    assert not client.env.exists() and configured(client) == []


def test_a_key_that_may_not_list_the_models_is_saved_and_said(client, says):
    says.answer = (403, {"error": {"message": f"no scope, {KEY}"}})
    said = save(client, "OPENAI_API_KEY").json()
    assert said["saved"] is True and said["works"] is None
    assert said["note"].startswith("OpenAI answered HTTP 403") and KEY not in said["note"]


@pytest.mark.parametrize("token, words", [
    ({"role": "read"}, ""), ({"role": "write"}, "Read is enough"),
    ({"role": "fineGrained", "fineGrained": {"scoped": [], "canReadGatedRepos": True}}, ""),
    ({"role": "fineGrained", "fineGrained": {"scoped": []}}, "may read gated repos")])
def test_what_a_hugging_face_token_may_do(client, says, token, words):
    says.answer = (200, {"auth": {"accessToken": token}})
    note = save(client, "HF_TOKEN").json()["note"]
    assert words in note and bool(note) == bool(words)


def test_only_the_keys_of_these_services(client, says, monkeypatch):
    for call in (save(client, "PATH"), client.delete("/settings/model-key/PATH")):
        assert call.status_code == 404 and "There are: HF_TOKEN, ANTHROPIC" in call.text
    # .env never counts more than what Manifold was started with.
    monkeypatch.setattr(main, "STARTED_WITH", {"HF_TOKEN": "hf_from_the_shell"})
    for call in (save(client, "HF_TOKEN"), client.delete("/settings/model-key/HF_TOKEN")):
        assert call.status_code == 409 and "Change it there" in call.json()["detail"]
        assert "hf_from" not in call.text
    assert says.asked == [] and not client.env.exists()


@pytest.mark.parametrize("key", ["cl\u00e9-s3cr3t", "line\ns3cr3t", "has #s3cr3t s3cr3t"])
def test_a_key_that_env_cannot_hold(client, says, key):
    said = save(client, "HF_TOKEN", key)
    assert said.status_code == 422 and "s3cr3t" not in said.text and says.asked == []


def test_the_key_is_told_to_nobody(client, says, caplog):
    caplog.set_level(logging.DEBUG)
    save(client, "HF_TOKEN")
    says.answer = (401, None)
    save(client, "OPENAI_API_KEY")
    rows = [r for r in client.get("/audit").json()["entries"]
            if r["action"] == "settings_model_key"]
    assert [r["detail"] for r in rows] == ["HF_TOKEN saved to .env (it works)"]
    assert KEY not in client.get("/audit").text + client.get("/settings/status").text
    assert KEY not in caplog.text


def test_who_may_and_which_there_are():
    assert ROUTE_ROLES[("POST", "/settings/model-key")] == "admin"
    assert ROUTE_ROLES[("DELETE", "/settings/model-key/{name}")] == "admin"
    mine = model_keys.services(HubSettings(api_brains=(
        ApiBrain("ours", "https://llm.example/v1/", "m", "OUR_KEY"),
        ApiBrain("other", "https://llm.example/v2", "n", "OUR_KEY"),
        ApiBrain("open", "https://open.example/v1", "o", ""))))
    assert list(mine) == ["HF_TOKEN", "OUR_KEY"]
    assert mine["OUR_KEY"] == model_keys.Service("ours", "https://llm.example/v1/models")


def test_mock_mode_asks_nobody(client, says, tmp_path, monkeypatch):
    monkeypatch.delenv("MANIFOLD_MOCK_FORCE", raising=False)
    folder = tmp_path / "mock"
    folder.mkdir()
    with TestClient(main.create_app(make_settings(folder), mock=True,
                                    env_path=folder / ".env")) as mock:
        said = save(mock, "HF_TOKEN").json()
        assert said["works"] is None and "mock mode" in said["note"]
    assert says.asked == []
