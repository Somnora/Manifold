"""A viewer may look at everything and act on nothing. A key in somebody's command would
let them act, so it is taken out of each answer they get (Phase 413)."""

import asyncio
import json
import threading

import pytest
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.testclient import TestClient

from app.auth import ROUTE_ROLES
from app.client_configs import SUPPORTED_CLIENTS, generate_client_config
from app.redact import GONE
from app.viewer import ForAViewer, without_secrets
from tests.test_rbac import auth_app, operator, owner, viewer  # noqa: F401

KEY = "hf_madeUpToken0123456789abcd"
ARGS = f"--data x --password=correcthorse {KEY} --hub $HF_TOKEN"


@pytest.fixture
def job(owner):  # noqa: F811
    queue = owner.app.state.queue
    task = queue.enqueue(template="script-run", parameters={"script": "a.py", "args": ARGS})
    queue.append_log(task, f"logged in with {KEY}")
    queue.append_log(task, "an epoch is over")
    queue.mark_finished(task, exit_code=1, output_paths=[], error=f"401 for {KEY}")
    return task


def test_a_viewer_reads_a_job_without_its_keys(job, viewer, operator):  # noqa: F811
    for path in ("/tasks", f"/tasks/{job}", f"/tasks/{job}/logs", f"/tasks/{job}/logs/stream"):
        theirs, whole = viewer.get(path), operator.get(path)
        assert KEY in whole.text and "x-manifold-redacted" not in whole.headers
        assert KEY not in theirs.text and "correcthorse" not in theirs.text and GONE in theirs.text
        assert theirs.status_code == whole.status_code == 200
    said = viewer.get(f"/tasks/{job}").json()
    assert said["parameters"] == {"script": "a.py",
                                  "args": f"--data x --password={GONE} {GONE} --hub $HF_TOKEN"}
    assert {**said, "parameters": 0, "error": 0} == {
        **operator.get(f"/tasks/{job}").json(), "parameters": 0, "error": 0}
    lines = viewer.get(f"/tasks/{job}/logs/stream").text
    assert "an epoch is over" in lines and lines.count("data: ") == \
        operator.get(f"/tasks/{job}/logs/stream").text.count("data: ")


def test_our_own_keys_go_whatever_they_look_like(job, viewer, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MANIFOLD_PROXY_KEY", "an epoch is over")
    assert viewer.get(f"/tasks/{job}/logs").json()["lines"][1]["line"] == GONE


def test_what_holds_no_key_is_the_same_answer(viewer, operator):  # noqa: F811
    """Nothing that a page needs is taken for a secret by its name."""
    asked = 0
    for (method, path), role in ROUTE_ROLES.items():
        if method != "GET" or role != "viewer" or "{" in path or path == "/health":
            continue
        theirs, whole = viewer.get(path), operator.get(path)
        assert theirs.status_code == whole.status_code, path
        assert "x-manifold-redacted" not in theirs.headers, (path, theirs.text[:300])
        asked += 1
    assert asked > 25


@pytest.mark.parametrize("auth_mode", ["proxy_key", "api_token", "open"])
@pytest.mark.parametrize("name", SUPPORTED_CLIENTS)
def test_how_to_connect_an_agent_stays_whole(name, auth_mode):
    """It names the variable that holds the key, in the form of each program."""
    said = generate_client_config(name, base_url="http://x:8000", model="qwen",
                                  auth_mode=auth_mode, ready_models=("qwen",))
    assert without_secrets(json.dumps(said))[1] == 0


def answer_of(response):
    """The answer as a viewer's program gets it."""
    async def app(scope, receive, send):
        await response(scope, receive, ForAViewer(send))
    return TestClient(app).get("/")


def test_an_answer_keeps_its_form():
    given = {"a": [1, 2.5, None, True, "ü"], "command": f"x {KEY}",
             "\"b\"": {"token": "$HF_TOKEN"}}
    said = answer_of(JSONResponse(given, 409, {"x-a": "b"}))
    assert said.json() == {**given, "command": f"x {GONE}"} and said.status_code == 409
    assert said.headers["x-a"] == "b" and said.headers["x-manifold-redacted"] == "1"
    assert int(said.headers["content-length"]) == len(said.content)
    assert answer_of(Response(f"# A run\n`x {KEY}`\n", media_type="text/markdown")).text == (
        f"# A run\n`x {GONE}`\n")


@pytest.mark.parametrize("body, kind", [
    (f'{{"cut off": "{KEY}', "application/json"), (KEY, "application/octet-stream"),
    ("[" * 100_000, "application/json"), ("", "application/json")])
def test_what_is_no_json_gets_through(body, kind):
    said = answer_of(Response(body, media_type=kind)).text
    assert said == (body.replace(KEY, GONE) if kind.endswith("json") else body)


def test_a_stream_arrives_piece_by_piece():
    """Each event at once, not all of them at the end."""
    sent = []

    async def events():
        for n in range(3):
            sent.append(n)
            yield f'id: {n}\ndata: {{"line":"{n} {KEY}"}}\n\n'
            yield ": still there\n\n"

    async def look():
        got = []

        async def send(message):
            if message.get("body"):
                got.append((len(sent), message["body"].decode()))

        async def receive():
            await asyncio.sleep(60)
        await StreamingResponse(events(), media_type="text/event-stream")(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, ForAViewer(send))
        return got

    got = asyncio.run(look())
    assert got[:2] == [(1, f'id: 0\ndata: {{"line":"0 {GONE}"}}\n\n'), (1, ": still there\n\n")]
    assert len(got) == 6


def test_a_large_answer_does_not_stop_the_others(monkeypatch):
    """A second of looking through one answer must not be a second for everybody.
    Which thread looks is asked, not how long it takes: a busy computer pauses too."""
    looked_in = []

    def looks(text):
        looked_in.append(threading.current_thread())
        return without_secrets(text)

    monkeypatch.setattr("app.viewer.without_secrets", looks)
    sent = []

    async def send(message):
        sent.append(message)

    async def answer(rows: int):
        body = json.dumps({"rows": ["python a.py --out /data/outputs/run"] * rows, "last": KEY})
        await Response(body, media_type="application/json")(
            {"type": "http"}, None, ForAViewer(send))

    asyncio.run(answer(10))
    asyncio.run(answer(9000))
    small, large = looked_in
    assert small is threading.main_thread()
    assert large is not threading.main_thread()
    assert KEY.encode() not in sent[-1]["body"] and GONE.encode() in sent[-1]["body"]
