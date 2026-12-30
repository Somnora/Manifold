"""Signing in to Google from the app (Phase 476). A script stands in for
gcloud; no test opens Google's page (conftest.py hides the real program)."""

import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient

from app import google_login, main
from app.google_login import GoogleLogin
from app.providers.base import ProviderAuthRefused, ProviderUnreachable
from app.providers.gcp_provider import RealGCPProvider
from tests.test_settings import make_unconfigured_app

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in is a shell script")

SIGNED_IN = 'echo "$@" > "$0.asked"; echo "Credentials saved to file"'
# As the real one: a script that starts another program and waits for it.
WAITS = 'sleep 300 & echo $! > "$0.child"; echo "Your browser has been opened"; wait'
REFUSED = ('echo "Your browser has been opened to visit:"; '
           'echo "ERROR: (gcloud.auth.application-default.login) There was a problem '
           'with web authentication." >&2; exit 1')


@pytest.fixture
def gcloud(tmp_path):
    """gcloud(script) -> the path of a program that does that."""
    def make(script):
        path = tmp_path / "gcloud"
        path.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
        path.chmod(0o755)
        return str(path)
    return make


async def ended(login, seconds=20.0):
    for _ in range(int(seconds * 50)):
        if login.state != "waiting":
            return login.state
        await asyncio.sleep(0.02)
    raise AssertionError("still waiting")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def child_of(program):
    for _ in range(1000):
        try:
            return int(open(program + ".child", encoding="utf-8").read())
        except (OSError, ValueError):
            await asyncio.sleep(0.02)
    raise AssertionError("it did not start")


async def gone(pid):
    for _ in range(500):
        if not alive(pid):
            return True
        await asyncio.sleep(0.02)
    return False


async def test_it_asks_gcloud_for_the_login_that_manifold_uses(gcloud, tmp_path):
    done = []
    login = GoogleLogin(lambda: done.append(1))
    await login.start(gcloud(SIGNED_IN))
    assert await ended(login) == "done"
    assert (login.problem, done) == (None, [1])
    asked = (tmp_path / "gcloud.asked").read_text(encoding="utf-8")
    assert asked.split() == ["auth", "application-default", "login"]


async def test_a_cancelled_sign_in_is_said_in_plain_words(gcloud):
    login = GoogleLogin(lambda: None)
    await login.start(gcloud(
        'echo "ERROR: (gcloud.auth.application-default.login) (missing_code) '
        'Missing code parameter in response." >&2; exit 1'))
    assert await ended(login) == "failed"
    assert "cancelled" in login.problem and "missing_code" not in login.problem


async def test_what_gcloud_gives_as_the_reason_is_said(gcloud):
    done = []
    login = GoogleLogin(lambda: done.append(1))
    await login.start(gcloud(REFUSED))
    assert await ended(login) == "failed"
    assert login.problem == "gcloud said: There was a problem with web authentication."
    await login.start(gcloud("exit 3"))
    assert await ended(login) == "failed"
    assert login.problem == "gcloud ended without saying why."
    await login.start("/nowhere/gcloud")
    assert await ended(login) == "failed"
    assert login.problem.startswith("gcloud could not be started: ")
    assert not done


async def test_a_page_that_nobody_uses_is_given_up(gcloud):
    login = GoogleLogin(lambda: None, wait=0.5)
    program = gcloud(WAITS)
    await login.start(program)
    child = await child_of(program)
    assert await ended(login) == "failed"
    assert login.problem == "Nobody signed in within 0 minutes."
    assert await gone(child)


async def test_opening_the_page_again_ends_the_one_before(gcloud, tmp_path):
    login = GoogleLogin(lambda: None)
    program = gcloud(WAITS)
    await login.start(program)
    first = await child_of(program)
    os.unlink(program + ".child")
    await login.start(program)
    second = await child_of(program)
    assert login.state == "waiting" and await gone(first) and alive(second)
    await login.stop()
    assert login.state == "idle" and await gone(second)


# -- the routes -----------------------------------------------------------------

@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(main, "from_this_machine", lambda scope: True)
    with TestClient(make_unconfigured_app(tmp_path)) as client:
        yield client


def google(client):
    return client.app.state.orchestrator.providers.get_provider("gcp")


def test_somebody_signs_in_from_the_page(app, gcloud, monkeypatch):
    monkeypatch.setattr(google_login, "installed", lambda: gcloud(SIGNED_IN))
    google(app).login_needed = True
    assert app.get("/google-login").json() == {
        "state": "idle", "problem": None, "needed": True, "why_not": None}
    assert app.post("/google-login").json()["state"] == "waiting"
    end = time.monotonic() + 20
    while (said := app.get("/google-login").json())["state"] == "waiting":
        assert time.monotonic() < end
        time.sleep(0.02)
    # What Google said of the login before is not said of the new one.
    assert said == {"state": "done", "problem": None, "needed": None, "why_not": None}
    [row] = [r for r in app.get("/audit").json()["entries"] if r["action"] == "google_login"]
    assert row["actor"] == "api"


@pytest.mark.parametrize("case, words", [
    ("no gcloud", "gcloud program is not on this computer"),
    ("elsewhere", "opens on the computer Manifold runs on"),
    ("a file", "uses a credentials file"),
])
def test_where_it_cannot_be_done_the_page_says_why(app, gcloud, monkeypatch, case, words):
    program = gcloud(SIGNED_IN)
    monkeypatch.setattr(google_login, "installed",
                        lambda: None if case == "no gcloud" else program)
    if case == "elsewhere":
        monkeypatch.setattr(main, "from_this_machine", lambda scope: False)
    if case == "a file":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/keys/robot.json")
    assert words in app.get("/google-login").json()["why_not"]
    refused = app.post("/google-login")
    assert refused.status_code == 409 and words in refused.json()["detail"]
    assert app.get("/google-login").json()["state"] == "idle"
    assert not os.path.exists(program + ".asked")


def test_the_demo_opens_no_page_of_google(client, gcloud, monkeypatch):
    monkeypatch.setattr(google_login, "installed", lambda: gcloud(SIGNED_IN))
    assert client.post("/google-login").status_code == 409


# -- what Google says of the login -------------------------------------------------

class RefreshError(Exception):
    def __init__(self, text, retryable=False):
        super().__init__(text)
        self.retryable = retryable


def raises(error):
    def ask():
        raise error
    return ask


async def test_google_s_answer_says_whether_somebody_has_to_sign_in(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    cloud = RealGCPProvider("crop-models", "us-central1-a")
    assert cloud.login_needed is None
    with pytest.raises(ProviderAuthRefused, match="has expired"):
        await cloud._read(raises(RefreshError("Reauthentication is needed.")))
    assert cloud.login_needed is True
    # Google's login service has an outage: nobody has to sign in for that.
    cloud.login_needed = None
    with pytest.raises(ProviderUnreachable) as outage:
        await cloud._read(raises(RefreshError("503 backend error", retryable=True)))
    assert not isinstance(outage.value, ProviderAuthRefused)
    assert cloud.login_needed is None
    assert await cloud._read(lambda: "machines") == "machines"
    assert cloud.login_needed is False


# Google's own words for each, as its client library hands them on.
ASKED = "GET https://compute.googleapis.com/compute/v1/projects/crop-models/aggregated/instances: "


@pytest.mark.parametrize("kind, words, said, page", [
    ("NotFound", "The resource 'projects/crop-models' was not found",
     "Google knows no project 'crop-models'", "/cloud-resource-manager"),
    ("Forbidden", "Compute Engine API has not been used in project 1234 before or it is disabled. "
                  "Enable it by visiting https://console.developers.google.com/x then retry.",
     "is not switched on in the project 'crop-models'",
     "/apis/library/compute.googleapis.com?project=crop-models"),
    ("Forbidden", "This API method requires billing to be enabled. Please enable billing on "
                  "project #1234 by visiting https://console.developers.google.com/y then retry.",
     "has no billing account", "/billing/linkedaccount?project=crop-models"),
    ("Forbidden", "Required 'compute.instances.list' permission for 'projects/crop-models'",
     "has no right to do that in the project 'crop-models' (compute.instances.list)",
     "/iam-admin/iam?project=crop-models")])
async def test_what_is_wrong_with_the_project_is_said_in_words(monkeypatch, kind, words, said, page):
    """A wrong ID was "404 GET https://compute.googleapis.com/...", beside a
    button to sign in, which somebody had just done (Phase 536)."""
    from google.api_core import exceptions
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    cloud = RealGCPProvider("crop-models", "us-central1-a")
    cloud.login_needed = True
    for call in (cloud._read, lambda ask: cloud._order("delete the machine", ask)):
        with pytest.raises(ProviderAuthRefused) as refused:
            await call(raises(getattr(exceptions, kind)(ASKED + words)))
        text = str(refused.value)
        assert said in text and text.endswith("https://console.cloud.google.com" + page)
        assert "GET http" not in text and cloud.login_needed is False


async def test_any_other_no_of_google_is_passed_on_as_it_is(monkeypatch):
    from google.api_core import exceptions
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    cloud = RealGCPProvider("crop-models", "us-central1-a")
    for no in (exceptions.NotFound(ASKED + "The resource 'projects/crop-models/zones/x' was not found"),
               exceptions.Forbidden(ASKED + "Quota 'GPUS_ALL_REGIONS' exceeded.  Limit: 0.0 globally."),
               exceptions.InternalServerError(ASKED + "Required 'x' permission, it seems")):
        with pytest.raises(ProviderUnreachable, match="Google gave no usable answer: ") as said:
            await cloud._read(raises(no))
        assert not isinstance(said.value, ProviderAuthRefused) and cloud.login_needed is None


async def test_a_refused_file_is_not_called_an_expired_login(monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    cloud = RealGCPProvider("crop-models", "us-central1-a", "/keys/robot.json")
    with pytest.raises(ProviderAuthRefused, match="no longer accepts the credentials file") as said:
        await cloud._read(raises(RefreshError("invalid_grant: Invalid JWT Signature.")))
    assert "gcloud auth" not in str(said.value)
    assert cloud.login_needed is None
