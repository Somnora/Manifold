"""Phase 426: a launch whose answer got lost was asked for again, and that was
a second machine. The backend carries a request out once for each name it is
sent under, and the MCP bridge sends the same name again."""

import asyncio
import json

import httpx
import pytest

from app import mcp_server
from app.config import Guardrails
from app.db import Database
from app.once import CUT_OFF, Once

from tests.conftest import make_settings

A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}


@pytest.fixture
def settings(tmp_path):
    """Room for a second machine. With the limit of one it was refused."""
    return make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=4, max_hourly_spend_usd=20.0))


def launch(client, name=None, **more):
    return client.post("/instances", json=A10 | more,
                       headers={"Idempotency-Key": name} if name else {})


def machines(client):
    return client.get("/launches").json()["launches"]


# -- the backend ------------------------------------------------------------------


def test_the_second_gets_the_answer_of_the_first(client):
    first, again = launch(client, "a"), launch(client, "a")
    assert first.status_code == again.status_code == 202
    assert first.json() == again.json() and len(machines(client)) == 1
    assert "idempotent-replayed" not in first.headers
    assert again.headers["idempotent-replayed"] == "true"


def test_another_name_or_none_is_another_request(client):
    ids = {launch(client, name).json()["launch"]["id"] for name in ("a", None)}
    assert len(ids) == 2 == len(machines(client))
    # Not about this launch: another address has names of its own.
    assert client.post("/tasks", json={"template": "no-such"},
                       headers={"Idempotency-Key": "a"}).status_code == 404


def test_a_refusal_is_an_answer_too(client):
    first = launch(client, "a", region="nowhere")
    again = launch(client, "a", region="nowhere")
    assert first.status_code == again.status_code >= 400
    assert first.json()["detail"] == again.json()["detail"] and not machines(client)


class Slow:
    """An app whose one route takes until it is told to go on."""

    def __init__(self, fails=False):
        self.go, self.asked, self.fails = asyncio.Event(), 0, fails

    async def __call__(self, scope, receive, send):
        self.asked += 1
        await self.go.wait()
        if self.fails:
            raise RuntimeError("no")
        body = json.dumps({"nr": self.asked}).encode()
        await send({"type": "http.response.start", "status": 202, "headers": []})
        await send({"type": "http.response.body", "body": body[:3], "more_body": True})
        await send({"type": "http.response.body", "body": body[3:]})


def asking(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app, raise_app_exceptions=False),
                             base_url="http://manifold")


async def test_one_that_is_still_at_work_is_waited_for(tmp_path):
    slow = Slow()
    async with asking(Once(slow, Database(str(tmp_path / "m.db")))) as client:
        two = [asyncio.create_task(client.post("/x", headers={"Idempotency-Key": "a"}))
               for _ in range(2)]
        await asyncio.sleep(0.05)
        slow.go.set()
        answers = [await one for one in two]
    assert slow.asked == 1 and [a.json() for a in answers] == [{"nr": 1}] * 2


async def test_one_that_never_ended_is_not_done_again_unseen(tmp_path):
    """Manifold was closed while it worked on it, and is there again."""
    db, slow = Database(str(tmp_path / "m.db")), Slow()
    async with asking(Once(slow, db)) as client:
        cut = asyncio.create_task(client.post("/x", headers={"Idempotency-Key": "a"}))
        await asyncio.sleep(0.05)
        cut.cancel()
        await asyncio.gather(cut, return_exceptions=True)
    slow.go.set()
    async with asking(Once(slow, db)) as client:
        again = await client.post("/x", headers={"Idempotency-Key": "a"})
        assert (again.status_code, again.json()["detail"]) == (409, CUT_OFF) and slow.asked == 1
        assert (await client.post("/x", headers={"Idempotency-Key": "b"})).json() == {"nr": 2}


async def test_one_that_failed_says_so(tmp_path):
    slow = Slow(fails=True)
    slow.go.set()
    async with asking(Once(slow, Database(str(tmp_path / "m.db")))) as client:
        assert (await client.post("/x", headers={"Idempotency-Key": "a"})).status_code == 500
        assert (await client.post("/x", headers={"Idempotency-Key": "a"})).status_code == 409


async def test_callers_do_not_share_names(tmp_path):
    from app.auth import bind_principal
    slow = Slow()
    slow.go.set()
    async with asking(Once(slow, Database(str(tmp_path / "m.db")))) as client:
        said = []
        for who in ("ann", "ben", "ann"):
            bind_principal(who)
            said.append((await client.post("/x", headers={"Idempotency-Key": "a"})).json()["nr"])
        bind_principal(None)
    assert said == [1, 2, 1]


async def test_models_are_asked_as_often_as_somebody_asks(tmp_path):
    slow = Slow()
    slow.go.set()
    async with asking(Once(slow, Database(str(tmp_path / "m.db")))) as client:
        for nr in (1, 2):
            answer = await client.post("/v1/responses", headers={"Idempotency-Key": "a"})
            assert answer.json() == {"nr": nr}


async def test_a_full_disk_does_not_stop_a_launch(tmp_path, monkeypatch):
    import sqlite3
    db, slow = Database(str(tmp_path / "m.db")), Slow()
    slow.go.set()

    def full(*_args):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(db, "ask_once", full)
    monkeypatch.setattr(db, "answer_once", full)
    async with asking(Once(slow, db)) as client:
        assert (await client.post("/x", headers={"Idempotency-Key": "a"})).json() == {"nr": 1}


def test_names_are_forgotten_after_a_day(tmp_path):
    db = Database(str(tmp_path / "m.db"))
    db.ask_once("old")
    db._execute("UPDATE asked_once SET at = '2026-01-01T00:00:00+00:00'")
    db.ask_once("new")
    assert db.asked_once("old") is None and db.asked_once("new") == {"status": None, "answer": None}


# -- the bridge ---------------------------------------------------------------------


@pytest.fixture
def bridge(client, monkeypatch):
    """The bridge in front of the real routes. `lose` says after how many
    answers the connection breaks; what was asked for has happened then."""
    lose: list[type[Exception]] = []

    async def pass_on(request: httpx.Request) -> httpx.Response:
        answer = await asyncio.to_thread(
            client.request, request.method, request.url.raw_path.decode(),
            content=request.content, headers=dict(request.headers))
        if request.method == "POST" and request.url.path != "/audit/agent" and lose:
            raise lose.pop()("gone", request=request)
        return httpx.Response(answer.status_code, content=answer.content, headers=answer.headers)

    http = httpx.AsyncClient(transport=httpx.MockTransport(pass_on), base_url="http://manifold")
    monkeypatch.setattr(mcp_server, "_client", http)
    monkeypatch.setattr(mcp_server, "_unanswered", {})
    return lose


def ask_for_a_machine(purpose="a test"):
    return mcp_server.launch_gpu(A10["instance_type"], A10["region"], A10["filesystem"], purpose)


@pytest.mark.parametrize("lost", [httpx.ReadTimeout, httpx.RemoteProtocolError])
async def test_a_launch_whose_answer_got_lost_is_not_bought_twice(client, bridge, lost):
    bridge.append(lost)
    assert "MAY HAVE LANDED" in (await ask_for_a_machine())["error"]
    again = await ask_for_a_machine("the same in other words")
    [only] = machines(client)
    assert again["launch"]["id"] == only["id"] and "had arrived" in again["already_asked"]
    # It has been told. Now it means another one.
    third = await ask_for_a_machine()
    assert "already_asked" not in third and len(machines(client)) == 2


async def test_two_that_are_asked_for_at_once_are_two(client, bridge):
    both = await asyncio.gather(ask_for_a_machine(), ask_for_a_machine())
    assert len({one["launch"]["id"] for one in both}) == 2


async def test_a_quarter_of_an_hour_later_it_is_a_new_request(client, bridge, monkeypatch):
    bridge.append(httpx.ReadTimeout)
    await ask_for_a_machine()
    monkeypatch.setattr(mcp_server, "SAME_REQUEST_SECONDS", 0.0)
    assert "already_asked" not in await ask_for_a_machine()
    assert len(machines(client)) == 2


async def test_a_call_that_the_agent_gave_up_on(client, bridge, monkeypatch):
    """The client of the bridge cancels a call that takes too long for it."""
    real = mcp_server._http().request

    async def too_long(*args, **kwargs):
        await real(*args, **kwargs)
        await asyncio.sleep(30)

    monkeypatch.setattr(mcp_server._http(), "request", too_long)
    call = asyncio.create_task(ask_for_a_machine())
    while not machines(client):
        await asyncio.sleep(0.01)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    monkeypatch.setattr(mcp_server._http(), "request", real)
    assert "already_asked" in await ask_for_a_machine() and len(machines(client)) == 1


def test_every_tool_that_starts_something_is_on_the_list():
    tools = {tool.name for tool in mcp_server.mcp._tool_manager.list_tools()}
    assert mcp_server.STARTS_SOMETHING <= tools
