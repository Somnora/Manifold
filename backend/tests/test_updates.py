"""Phase 142: the app says that there is a newer version. Nothing here asks
GitHub: `latest_release` is the only function that does, and it gets a
stand-in for the network."""

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import updates
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.notifications import NotificationCenter
from app.preferences import PreferenceStore, Preferences
from app.updates import UpdateCheck, latest_release, numbers


@pytest.fixture
def made(tmp_path):
    from app.db import Database
    db = Database(tmp_path / "updates.db")
    prefs = PreferenceStore(db, Preferences())
    asked = []

    def make(current="0.3.2", answer="v0.3.3"):
        async def fetch():
            asked.append(answer)
            if isinstance(answer, Exception):
                raise answer
            return answer
        center = NotificationCenter(db, prefs, sender=lambda title, body: None)
        return UpdateCheck(current, fetch, db, center, prefs)

    def bell():
        return [n["title"] for n in db.list_notifications(limit=50)
                if n["kind"] == "update_available"]
    make.asked, make.bell, make.prefs, make.db = asked, bell, prefs, db
    yield make
    db.close()


@pytest.mark.parametrize("text, expected", [
    ("v0.3.10", (0, 3, 10)), ("0.3.2", (0, 3, 2)), ("unknown", None), (None, None),
    ("", None), ("v0.4.0-rc1", None), ("0.3", None), ("1.2.3\n", None)])
def test_a_version_is_three_numbers(text, expected):
    assert numbers(text) == expected


@pytest.mark.parametrize("current, answer, newer, told", [
    ("0.3.2", "v0.3.3", True, ["Manifold 0.3.3 is available"]),
    ("0.3.9", "v0.3.10", True, ["Manifold 0.3.10 is available"]),
    ("0.3.3", "v0.3.3", False, []),
    ("0.4.0", "v0.3.3", False, []),         # built from the source
    ("unknown", "v0.3.3", None, []),
])
async def test_only_a_newer_version_is_told(made, current, answer, newer, told):
    check = made(current, answer)
    assert (check.state()["latest"], check.state()["newer"]) == (None, None)
    await check.look()
    assert check.state()["newer"] is newer
    assert made.bell() == told


async def test_it_is_told_once_and_asked_once_a_day(made, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(updates.time, "monotonic", lambda: clock[0])
    check = made()
    for _ in range(3):
        await check.look()
    assert len(made.asked) == 1
    clock[0] += updates.ASK_EVERY_SECONDS
    await check.look()
    await made().look()                     # the app was started again
    assert len(made.asked) == 3
    assert made.bell() == ["Manifold 0.3.3 is available"]
    made.db.clear_notifications()           # somebody empties the bell
    await made().look()
    assert made.bell() == []
    await made(answer="v0.3.4").look()
    assert made.bell() == ["Manifold 0.3.4 is available"]


async def test_switched_off_nothing_is_asked(made):
    made.prefs.update({"notifications": {"update_available": False}})
    check = made()
    await check.look()
    assert (made.asked, check.state()["asks"]) == ([], False)
    made.prefs.update({"notifications": {"update_available": True}})
    await check.look()                      # no restart needed
    assert (len(made.asked), check.state()["asks"]) == (1, True)


@pytest.mark.parametrize("answer", [httpx.ConnectError("offline"), "nightly"])
async def test_no_answer_is_not_up_to_date(made, monkeypatch, answer):
    """And the next look asks again: it does not wait for a day."""
    monkeypatch.setattr(updates, "FIRST_AFTER_SECONDS", 0)
    monkeypatch.setattr(updates, "LOOK_EVERY_SECONDS", 0.01)
    check = made(answer=answer)
    check.start()
    async with asyncio.timeout(20):
        while len(made.asked) < 3:
            await asyncio.sleep(0.01)
    assert (check.state()["latest"], check.state()["newer"]) == (None, None)
    await check.stop()
    assert made.bell() == []


async def test_what_is_sent_says_nothing_about_anybody(monkeypatch):
    sent = []

    def answer(request):
        sent.append(request)
        return httpx.Response(200, json={"tag_name": "v9.9.9"})
    real = httpx.AsyncClient
    monkeypatch.setattr(updates.httpx, "AsyncClient", lambda **kw: real(
        transport=httpx.MockTransport(answer), **kw))
    assert await latest_release() == "v9.9.9"
    (request,) = sent
    assert (request.method, str(request.url), request.content) == ("GET", updates.LATEST_URL, b"")
    assert request.headers["user-agent"] == "Manifold"
    assert set(request.headers) <= {"host", "accept", "accept-encoding", "connection", "user-agent"}


def test_the_route_and_a_test_app_that_asks_nobody(client):
    got = client.get("/updates").json()
    assert got["current"] == client.get("/health").json()["version"]
    assert (got["latest"], got["newer"], got["asks"]) == (None, None, False)


@pytest.mark.parametrize("mock", [True, False])
def test_mock_mode_asks_nobody(settings, tmp_path, monkeypatch, mock):
    async def fetch():
        return "v999.0.0"
    monkeypatch.setattr(updates, "FIRST_AFTER_SECONDS", 0)
    app = create_app(settings, lambda_client=MockLambdaClient(), mock=mock,
                     env_path=tmp_path / ".env", custom_templates_dir=tmp_path / "templates",
                     research_keys_path=tmp_path / "keys.env",
                     notification_sender=lambda title, body: None, latest_release=fetch)
    with TestClient(app) as client:
        deadline = time.monotonic() + 20
        while (got := client.get("/updates").json())["latest"] is None and (
                not mock and time.monotonic() < deadline):
            time.sleep(0.02)
        assert (got["asks"], got["latest"]) == ((False, None) if mock else (True, "999.0.0"))
