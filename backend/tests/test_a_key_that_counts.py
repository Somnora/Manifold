"""A key saved on the Settings page counts after the next start as well.

.env never counts more than what Manifold was started with, and config.yaml
counts before it for Google's three. A key was tried, saved and used, and the
next start went back to the old one without a word (Phase 524).
"""

import pytest
import yaml

from app import config, main
from app.config import load_settings
from tests.test_settings import make_unconfigured_app
from fastapi.testclient import TestClient

ROUTES = {
    "LAMBDA_API_KEY": ("lambda-key", {"api_key": "new-key-1"}),
    "SHADEFORM_API_KEY": ("shadeform-key", {"api_key": "new-key-1"}),
    "S3_ACCESS_KEY_ID": ("s3-keys", {"access_key_id": "new-key-1",
                                     "secret_access_key": "secret-2"}),
    "S3_SECRET_ACCESS_KEY": ("s3-keys", {"access_key_id": "key-1",
                                         "secret_access_key": "new-key-1"}),
    "GCP_PROJECT_ID": ("gcp-config", {"project_id": "new-key-1"}),
    "GCP_DEFAULT_ZONE": ("gcp-config", {"project_id": "my-project",
                                        "default_zone": "new-key-1"}),
}


@pytest.fixture
def api(tmp_path):
    def no_cloud(key):
        raise AssertionError("a cloud was asked")
    with TestClient(make_unconfigured_app(tmp_path, lambda_client_factory=no_cloud)) as client:
        yield client


@pytest.mark.parametrize("name", ROUTES)
@pytest.mark.parametrize("exported", ["old-key-0", ""])
def test_what_the_next_start_would_not_read_is_not_saved(
        api, tmp_path, monkeypatch, name, exported):
    monkeypatch.setitem(main.STARTED_WITH, name, exported)
    route, body = ROUTES[name]
    said = api.post(f"/settings/{route}", json=body)
    assert said.status_code == 409
    assert said.json()["detail"].startswith(f"Not saved. {name} is set in the environment")
    assert "-key-" not in said.text and not (tmp_path / ".env").exists()


def test_the_same_value_may_be_saved(client, monkeypatch):
    """Whoever changes the zone sends the project along."""
    monkeypatch.setitem(main.STARTED_WITH, "GCP_PROJECT_ID", "my-project")
    said = client.post("/settings/gcp-config", json={
        "project_id": "my-project", "default_zone": "europe-west4-a"})
    assert said.status_code == 200, said.text


def test_what_config_yaml_names_is_changed_there(tmp_path, monkeypatch):
    for name in ("GCP_PROJECT_ID", "GCP_DEFAULT_ZONE", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.setenv(name, "")
    path = tmp_path / "of-the-user.yaml"
    path.write_text(yaml.safe_dump({"gcp": {"project_id": "from-yaml", "default_zone": None,
                                            "zone": "typo"}}), encoding="utf-8")
    loaded = load_settings(config_path=path, env_path=tmp_path / "no.env")
    assert loaded.gcp.project_id == "from-yaml" and loaded.gcp_in_config == ("project_id",)
    assert "gcp.zone: not a setting" in loaded.config_ignored     # still named

    with TestClient(main.create_app(loaded, mock=True, env_path=tmp_path / ".env")) as other:
        said = other.post("/settings/gcp-config", json={"project_id": "my-project"})
        assert said.status_code == 409 and "gcp.project_id in config.yaml" in said.text
        said = other.post("/settings/gcp-config", json={
            "project_id": "from-yaml", "default_zone": "europe-west4-a"})
        assert said.status_code == 200, said.text


def test_what_is_exported_does_count_first(tmp_path, monkeypatch):
    """The reason for all this, asked of the loader itself."""
    for exported in ("old", ""):
        monkeypatch.setenv("LAMBDA_API_KEY", exported)
        (tmp_path / ".env").write_text("LAMBDA_API_KEY=new\n", encoding="utf-8")
        settings = load_settings(config_path=tmp_path / "no.yaml", env_path=tmp_path / ".env")
        assert settings.lambda_api_key == exported
    assert config.STARTED_WITH is main.STARTED_WITH
