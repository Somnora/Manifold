"""The names in Manifold's .env (Phase 199)."""

import os

import pytest
from fastapi.testclient import TestClient

from app.config import ENV_NAMES, ENV_OR_GCP, REPO_ROOT, Settings, load_settings
from app.env_names import _core, without_effect
from tests.test_autopilot import build_app

NAMES = [*ENV_NAMES, *ENV_OR_GCP,
         *(brain.api_key_env for brain in Settings().hub.api_brains)]


def said(text: str, empty=NAMES) -> list[str]:
    return without_effect(text, NAMES, empty)


@pytest.mark.parametrize("name, meant", [
    ("HUGGINGFACE_TOKEN", "HF_TOKEN"), ("HUGGING_FACE_HUB_TOKEN", "HF_TOKEN"),
    ("HF_API_TOKEN", "HF_TOKEN"), ("hf_token", "HF_TOKEN"),
    ("LAMDA_API_KEY", "LAMBDA_API_KEY"), ("LAMBDA_LABS_API_KEY", "LAMBDA_API_KEY"),
    ("TAILSCALE_AUTH_KEY", "TAILSCALE_AUTHKEY"), ("TS_AUTHKEY", "TAILSCALE_AUTHKEY"),
    ("S3_ACCESS_KEY", "S3_ACCESS_KEY_ID"), ("S3_SECRET_KEY", "S3_SECRET_ACCESS_KEY"),
    ("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT_ID"), ("GCP_ZONE", "GCP_DEFAULT_ZONE"),
    ("MANIFOLD_TOKEN", "MANIFOLD_API_TOKEN"), ("SHADEFORM_KEY", "SHADEFORM_API_KEY"),
    ("GOOGLE_API_KEY", "GEMINI_API_KEY"), ("OPENAI_KEY", "OPENAI_API_KEY")])
def test_a_name_that_means_one_of_ours_is_reported(name, meant):
    assert said(f"# keys\n\n{name}=s3cret\n") == [
        f"{name} (line 3): Manifold reads {meant}, which is empty"]
    # Ours has a value: whoever reads the other one may keep it.
    assert said(f"{name}=s3cret\n", empty=[]) == []
    assert said(f"{name}=\n") == []


@pytest.mark.parametrize("name", [
    "GITHUB_TOKEN", "BRAVE_API_KEY", "API_KEY", "TOKEN", "HF_HOME", "OPENROUTER_API_KEY",
    "OPENAI_BASE_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "MANIFOLD_PORT"])
def test_a_name_of_somebody_else_is_not(name):
    """mcp_servers.json takes its secrets from here too."""
    assert said(f"{name}=x\n") == []


def test_each_name_is_told_from_the_others():
    assert len({_core(name) for name in NAMES}) == len(NAMES)


def test_a_key_that_stands_twice():
    """Written at the top of a copy of .env.example, which has it empty below."""
    assert said("HF_TOKEN=s3cret\n\nHF_TOKEN=\n") == [
        "HF_TOKEN (line 1): written again in line 3, where it is empty"]
    assert said("HF_TOKEN=old\nHF_TOKEN=new\n", empty=[]) == [
        "HF_TOKEN (line 1): written again in line 2, which counts"]
    assert said("HF_TOKEN=a\nHF_TOKEN=a\n", empty=[]) == []
    assert said("HF_TOKEN=\nHF_TOKEN=a\n", empty=[]) == []


@pytest.mark.parametrize("line", [
    "hf_s3cret", "HF_TOKEN: s3cret", "= s3cret", 'HF_TOKEN="s3cret'])
def test_a_line_that_cannot_be_read_is_counted_not_repeated(line):
    """It may be a key without its name."""
    assert said(f"# mine\n\n{line}\n") == ["line 3: not NAME=value"]


def test_the_template_is_fine():
    text = (REPO_ROOT / ".env.example").read_text()
    assert said(text) == []
    # Every name in it is one that is read.
    assert {line.split("=")[0] for line in text.splitlines()
            if line and not line.startswith("#")} <= set(NAMES)


@pytest.fixture
def load(tmp_path):
    before = dict(os.environ)       # load_dotenv writes into it
    for name in NAMES:
        os.environ.pop(name, None)

    def load(env: str, config: str = "") -> Settings:
        (tmp_path / ".env").write_text(env)
        (tmp_path / "config.yaml").write_text(config)
        return load_settings(tmp_path / "config.yaml", tmp_path / ".env")
    yield load
    os.environ.clear()
    os.environ.update(before)


def test_a_start_names_it_without_its_value(load, caplog):
    loaded = load("LAMBDA_API_KEY=abc\nHUGGINGFACE_TOKEN=s3cret\nhf_s3cret\n")
    assert loaded.env_ignored == (
        "HUGGINGFACE_TOKEN (line 2): Manifold reads HF_TOKEN, which is empty",
        "line 3: not NAME=value")
    assert "HUGGINGFACE_TOKEN" in caplog.text and "s3cret" not in caplog.text
    assert loaded.config_ignored == ()


def test_what_the_environment_or_config_yaml_says_is_not_empty(load, monkeypatch):
    env = "GCP_PROJECT=other\nHF_API_TOKEN=x\n"
    assert len(load(env).env_ignored) == 2
    monkeypatch.setenv("HF_TOKEN", "y")
    assert load(env, "gcp: {project_id: mine}\n").env_ignored == ()


def test_the_key_of_ones_own_api_brain_counts(load):
    brain = "hub: {api_brains: [{name: a, base_url: b, model: c, api_key_env: MISTRAL_API_KEY}]}\n"
    [told] = load("MISTRAL_KEY=x\n", brain).env_ignored
    assert told.endswith("Manifold reads MISTRAL_API_KEY, which is empty")
    assert load("MISTRAL_KEY=x\n").env_ignored == ()


def test_an_empty_zone_leaves_the_usual_one(load):
    """A copy of .env.example has the line, with nothing after the "="."""
    assert load((REPO_ROOT / ".env.example").read_text()).gcp.default_zone == "us-central1-a"
    os.environ.pop("GCP_DEFAULT_ZONE", None)
    assert load("GCP_DEFAULT_ZONE=europe-west4-a\n").gcp.default_zone == "europe-west4-a"


def test_the_bell_says_it_once(tmp_path, mock_client, mock_storage, mock_sidecar):
    for _ in range(2):
        with TestClient(build_app(tmp_path, mock_client, mock_storage, mock_sidecar, None,
                                  env_ignored=("line 3: not NAME=value",))) as client:
            told = [n for n in client.get("/notifications").json()["notifications"]
                    if n["kind"] == "setting_ignored"]
            assert len(told) == 1 and "line 3: not NAME=value" in told[0]["body"]
            assert ".env" in told[0]["title"]
