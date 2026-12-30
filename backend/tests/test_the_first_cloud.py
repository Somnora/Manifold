"""Somebody whose first cloud is Google or Shadeform (Phase 441).

The project was saved and used after a restart only, nothing said whether Google
let Manifold in, and the default cloud went on being Lambda, which had no key:
every launch that named no cloud was refused."""
import json
import os
import re
from pathlib import Path

import google.auth
import pytest
from fastapi.testclient import TestClient

from app import templates
from app.providers.shadeform_provider import MockShadeformProvider
from tests.test_google_library import ZONE, google_says, listed, no  # noqa: F401
from tests.test_settings import make_unconfigured_app

L4 = {"name": "nvidia-l4", "zone": f"https://x/zones/{ZONE}"}
ASKED = "GET acceleratorTypes"


@pytest.fixture
def newcomer(tmp_path):
    with TestClient(make_unconfigured_app(tmp_path)) as client:
        yield client


def default(client):
    return client.get("/preferences").json()["preferences"]["providers"]["default_provider"]


def save(client, project="crop-models", **more):
    answer = client.post("/settings/gcp-config", json={"project_id": project, **more})
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_a_project_is_used_at_once_and_is_the_default(newcomer, google_says):  # noqa: F811
    google_says(ASKED, listed("acceleratorTypes", L4))
    assert default(newcomer) == "lambda"
    assert save(newcomer) == {
        "valid": True, "applied_live": True, "problem": None, "note": None,
        "new_default": "gcp"}
    assert newcomer.get("/settings/status").json()["gcp_configured"] is True
    assert default(newcomer) == "gcp"
    types = newcomer.get("/instance-types", params={"provider": "gcp"}).json()
    assert ZONE in str(types["g2-standard-4"])
    rows = [row["detail"] for row in newcomer.get("/audit").json()["entries"]]
    assert "providers.default=gcp, because lambda is not set up" in rows
    assert not any("next backend start" in row for row in rows)


def test_a_login_that_is_missing_is_said_and_can_come_later(newcomer, google_says,  # noqa: F811
                                                            monkeypatch):
    signed_in = google.auth.default

    def nobody(**kw):
        raise google.auth.exceptions.DefaultCredentialsError(
            "Your default credentials were not found.")

    monkeypatch.setattr(google.auth, "default", nobody)
    said = save(newcomer)
    assert "gcloud auth application-default login" in said["problem"]
    assert said["applied_live"] is True
    # Signed in meanwhile, in a terminal: the same project again, no restart.
    monkeypatch.setattr(google.auth, "default", signed_in)
    google_says(ASKED, listed("acceleratorTypes", L4))
    assert save(newcomer)["problem"] is None


def test_what_google_refuses_is_said(newcomer, google_says):  # noqa: F811
    google_says(ASKED, no(403, "Compute Engine API has not been used in project crop-models"))
    said = save(newcomer)["problem"]
    assert "not switched on in the project 'crop-models'" in said
    assert "compute.googleapis.com?project=crop-models" in said     # where to do it


def test_a_mistyped_project_is_put_right_without_a_restart(newcomer, google_says,  # noqa: F811
                                                           tmp_path):
    google_says(ASKED, no(404, "The resource 'projects/crop-modls' was not found"))
    assert "crop-modls" in save(newcomer, "crop-modls")["problem"]
    google_says(ASKED, listed("acceleratorTypes", L4))
    said = save(newcomer)
    assert (said["applied_live"], said["problem"], said["note"]) == (True, None, None)
    cloud = newcomer.app.state.orchestrator.providers.get_provider("gcp")
    assert cloud.project_id == "crop-models"
    assert "GCP_PROJECT_ID=crop-models" in (tmp_path / ".env").read_text(encoding="utf-8")
    # And one that Google does not know is said at once, not after a restart.
    google_says(ASKED, no(404, "The resource 'projects/another-one' was not found"))
    assert "another-one" in save(newcomer, "another-one")["problem"]
    # A key file counts at once too.
    key = tmp_path / "sa.json"
    key.write_text("{}", encoding="utf-8")
    assert save(newcomer, credentials_file=str(key))["applied_live"] is True
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(key)


def test_a_default_that_works_is_nobodys_to_change(tmp_path, google_says):  # noqa: F811
    from tests.test_settings import MockLambdaClient
    google_says(ASKED, listed("acceleratorTypes", L4))
    app = make_unconfigured_app(tmp_path, lambda_client_factory=lambda key: MockLambdaClient())
    with TestClient(app) as client:
        assert client.post("/settings/lambda-key",
                           json={"api_key": "secret_12345678"}).json()["new_default"] is None
        assert save(client)["new_default"] is None and default(client) == "lambda"


def test_a_launch_that_names_no_cloud_goes_where_there_is_one(newcomer, google_says):  # noqa: F811
    google_says(ASKED, listed("acceleratorTypes", L4))
    ask = {"instance_type": "g2-standard-4", "region": ZONE, "filesystem": "",
           "ssh_key_name": "k"}
    refused = newcomer.post("/instances", json=ask)
    assert refused.status_code == 400 and "No Lambda API key" in refused.json()["detail"]
    save(newcomer)
    google_says("GET instances", listed("instances"))
    google_says("POST instances", no(403, "Quota 'GPUS_ALL_REGIONS' exceeded.  Limit: 0.0"))
    launch = newcomer.post("/instances", json=ask).json()["launch"]
    assert launch["provider"] == "gcp"
    # Lambda without a key is no cloud whose machines could not be counted.
    assert "cross_provider_warning" not in launch


def test_shadeform_first(tmp_path, monkeypatch):
    app = make_unconfigured_app(tmp_path)
    cloud = app.state.orchestrator.providers.get_provider("shadeform")
    monkeypatch.setattr("app.main.RealShadeformProvider", lambda key: MockShadeformProvider())
    monkeypatch.setattr(cloud, "list_instances", MockShadeformProvider().list_instances)
    with TestClient(app) as client:
        said = client.post("/settings/shadeform-key", json={"api_key": "sf-12345678"}).json()
        assert said["applied_live"] is True and said["new_default"] == "shadeform"
        assert default(client) == "shadeform"


def test_the_launch_form_offers_every_cloud(newcomer):
    """Shadeform could be the default cloud and had no button (Phase 443)."""
    form = (Path(__file__).parents[2] / "dashboard" / "components"
            / "LaunchForm.tsx").read_text(encoding="utf-8")
    offered = json.loads(re.search(r"const CLOUDS = (\[.*\]);", form)[1])
    clouds = newcomer.app.state.orchestrator.providers.items()
    assert sorted(offered) == sorted(name for name, _ in clouds)


def test_a_refused_job_does_not_send_anybody_to_shadeform():
    assert "Shadeform's machines have none" in templates.NO_FILESYSTEM
