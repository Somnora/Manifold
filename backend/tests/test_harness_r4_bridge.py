"""Phase 119, review round 4: the HTTP edge, the /v1 raw pass-through and
the text that promises undoability.

- conf20: a stream chunk nested too deeply for Python's json parser made
  the /v1/chat/completions RAW pass-through (X-Manifold-Raw: 1, n > 1 or
  logprobs) end the client's stream with internal_error. Round 3 fixed
  only the normalized path (feed_sse) and error_in_event. The raw path now
  forwards such a chunk untouched, like any other chunk that is not JSON.
- cont1: a lone UTF-16 surrogate (an unpaired escape such as \\ud83d) in
  any str field of a request body answered 500, not 422. Pydantic refuses
  it (string_unicode) in a constrained str field, but FastAPI's default
  validation handler echoes the input back, and Starlette cannot encode a
  lone surrogate as UTF-8. In a plain str (a list item) it reaches the
  runtime, whose refusal quotes it, and that HTTPException answer failed
  the same way. Two app-level handlers now send FastAPI's own answer, or
  the same JSON escaped when FastAPI's cannot be written; every body that
  could already be written is byte for byte what FastAPI sent before.
- Same class (values a request can carry that the backend could not
  answer or store): NaN and Infinity (1e400 reads as Infinity) in the 422
  echo, an infinite spend_limit_usd that was stored and wedged the session
  list, a token_budget past SQLite's 2**63 - 1, an event cursor past every
  row id, and a Last-Event-ID of superscript digits (isdigit() but not
  int()). Each was a 500.
- conf18: the guide said "Every build or test run is checkpointed first,
  so whatever it changes can be rolled back", and the system prompt of a
  session with no checkpoints said every file change waits for approval.
  In Docker a build or test runs unasked (owner decision 1), and in a
  folder that is not the top level of a git repository nothing it changes
  can be undone; git-ignored files never can. The text now says so; the
  gating is unchanged.

Everything runs against mocks: the conftest's MockModelClient, a
ScriptedModel and a temp SQLite file. No network, no Docker, no SSH.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.harness import prompts
from app.harness.approvals import required_class
from app.main import HarnessForkRequest, HarnessMessageRequest, HarnessSessionCreate
from tests.harness_support import Reply, ScriptedModel, build_harness_app, isolate_home
from tests.test_openai_proxy import serve_model

OWNER = "owner-token-for-r4-bridge"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
DOCS = Path(__file__).resolve().parents[2] / "docs"
GUIDE = DOCS / "agent-harness.md"


def flat(text: str) -> str:
    """Markdown with its line breaks folded, so a sentence can be searched
    for wherever the guide wraps it."""
    return " ".join(text.split())


# == conf20: the raw pass-through skips a chunk too deep to parse ===========================

# Python's C json decoder raises RecursionError (not a ValueError) at about
# 1,000 levels with the default recursion limit; 1,000 is the smallest
# chunk (about 2 KB) that does it, 100,000 the reviewer's.
SHALLOW_DEEP = "[" * 1_000 + "]" * 1_000
VERY_DEEP = "[" * 100_000 + "]" * 100_000


def _chunk(model: str, delta: dict, finish: str | None = None) -> str:
    return "data: " + json.dumps({
        "id": "chatcmpl-x", "object": "chat.completion.chunk", "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


def _stream_with_a_deep_chunk(mock_model, deep: str, *, deep_first: bool = False) -> None:
    async def chat_stream(port, payload):
        model = payload.get("model")
        if deep_first:
            yield "data: " + deep + "\n\n"
        yield _chunk(model, {"content": "Hello"})
        if not deep_first:
            yield "data: " + deep + "\n\n"
        yield _chunk(model, {"content": " world"})
        yield _chunk(model, {}, "stop")
        yield "data: [DONE]\n\n"
    mock_model.chat_stream = chat_stream


RAW_TRIGGERS = [
    pytest.param({"X-Manifold-Raw": "1"}, {}, id="x-manifold-raw"),
    pytest.param({}, {"logprobs": True}, id="logprobs"),
    pytest.param({}, {"n": 2}, id="n=2"),
]


@pytest.mark.parametrize("deep", [SHALLOW_DEEP, VERY_DEEP], ids=["1k", "100k"])
@pytest.mark.parametrize("deep_first", [False, True], ids=["middle", "first"])
@pytest.mark.parametrize("headers,extra", RAW_TRIGGERS)
def test_conf20_raw_pass_through_forwards_a_too_deep_chunk_and_goes_on(
        client, mock_model, caplog, headers, extra, deep, deep_first):
    serve_model(client, MODEL)
    _stream_with_a_deep_chunk(mock_model, deep, deep_first=deep_first)
    caplog.set_level(logging.ERROR)
    with client.stream("POST", "/v1/chat/completions", headers=headers,
                       json={"model": MODEL, "stream": True, **extra,
                             "messages": [{"role": "user", "content": "hi"}]}) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    # Every event of the server's stream reaches the client, the deep one
    # untouched ("the server's events, untouched"), and the stream ends
    # normally.
    assert "internal_error" not in text, text[:500]
    assert '"Hello"' in text and '" world"' in text
    assert "data: " + deep + "\n\n" in text
    assert text.rstrip().endswith("data: [DONE]")
    row = client.get("/gateway/metrics").json()["requests"][0]
    assert row["error"] is None and row["error_code"] is None, row
    assert not [r for r in caplog.records if "failed" in r.getMessage()]


def test_conf20_raw_pass_through_still_reads_an_upstream_error_chunk(client, mock_model):
    """The skip is only for a chunk that cannot be parsed: a parsed error
    chunk is still recorded as the upstream's error."""
    serve_model(client, MODEL)

    async def chat_stream(port, payload):
        yield _chunk(payload.get("model"), {"content": "Hello"})
        yield "data: " + SHALLOW_DEEP + "\n\n"
        yield 'data: {"error": {"message": "server fell over"}}\n\n'
    mock_model.chat_stream = chat_stream
    with client.stream("POST", "/v1/chat/completions", headers={"X-Manifold-Raw": "1"},
                       json={"model": MODEL, "stream": True,
                             "messages": [{"role": "user", "content": "hi"}]}) as resp:
        text = "".join(resp.iter_text())
    assert "server fell over" in text and "internal_error" not in text
    row = client.get("/gateway/metrics").json()["requests"][0]
    assert row["error_code"] is not None and row["error_code"] != "internal_error", row


# == cont1: a lone surrogate in a request body is a 422, never a 500 =======================

# The JSON text carries the escape itself (backslash, u, d, 8, 3, d): JSON
# allows it, and json.loads turns it into a lone surrogate that UTF-8
# cannot encode.
HIGH = "\\ud83d"
LOW = "\\udc80"


@pytest.fixture
def model():
    return ScriptedModel()


@pytest.fixture
def owner(tmp_path, monkeypatch, model):
    """The admin (the .env token) on the real app, auth on, one entered
    client so a run started by a request keeps its event loop."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"}) as client:
        yield client


def post_raw(client: TestClient, url: str, body: str):
    """POST a JSON text exactly as written (httpx's json= would refuse to
    encode a lone surrogate before sending it)."""
    return client.post(url, content=body.encode("ascii"),
                       headers={"Content-Type": "application/json"})


def assert_unicode_refusal(resp, field: str) -> None:
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    assert resp.headers["content-type"] == "application/json"
    body = json.loads(resp.content)          # the body is valid JSON ...
    resp.content.decode("utf-8")              # ... and valid UTF-8
    errors = body["detail"]
    assert [e["loc"] for e in errors] == [["body", field]], errors
    assert errors[0]["type"] == "string_unicode"


def session_count(client: TestClient) -> int:
    return len(client.app.state.harness.db.list_harness_sessions(limit=1000))


@pytest.mark.parametrize("field,escape", [("title", HIGH), ("title", LOW),
                                          ("message", HIGH), ("message", LOW),
                                          ("model", HIGH), ("note", LOW)])
def test_cont1_create_session_with_a_lone_surrogate_is_422_and_writes_nothing(
        owner, field, escape):
    fields = {"model": "scripted", field: f"bad {escape} text"}
    body = "{" + ", ".join(f'"{k}": "{v}"' for k, v in fields.items()) + "}"
    resp = post_raw(owner, "/harness/sessions", body)
    assert_unicode_refusal(resp, field)
    assert session_count(owner) == 0


@pytest.mark.parametrize("field", ["gated_classes", "mcp_servers"])
def test_cont1_a_lone_surrogate_in_a_list_item_is_refused_not_a_500(owner, field):
    """Pydantic refuses a lone surrogate only in a CONSTRAINED str field
    (one with a max_length): the items of gated_classes and mcp_servers
    are plain str. In round 4 such an item reached the runtime, whose
    refusal quoted the name (that sentence used to be a 500: Starlette's
    HTTPException answer could not encode it). Since round 5 every request
    body refuses text that cannot be stored before its handler runs, with
    the one sentence POST /tasks has always used."""
    from app.run_capsules import UNSTORABLE_TEXT

    resp = post_raw(owner, "/harness/sessions",
                    '{"model": "scripted", "' + field + '": ["x' + HIGH + '"]}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    assert json.loads(resp.content)["detail"] == UNSTORABLE_TEXT
    assert session_count(owner) == 0


def test_an_encodable_refusal_is_still_written_as_fastapi_writes_it(owner):
    """The HTTPException handler only steps in when FastAPI's answer
    cannot be written: a refusal quoting a plain non-ASCII character is
    still raw UTF-8, not escaped."""
    resp = owner.get("/harness/sessions/hs_caf\u00e9")
    assert resp.status_code == 404
    assert "café".encode("utf-8") in resp.content
    assert resp.content == json.dumps(
        {"detail": resp.json()["detail"]}, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")


@pytest.mark.parametrize("escape", [HIGH, LOW])
def test_cont1_fork_with_a_lone_surrogate_title_is_422_and_writes_nothing(
        owner, model, escape):
    model.push(Reply(content="Hello."))
    created = owner.post("/harness/sessions", json={"model": "scripted", "message": "hi"})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    db = owner.app.state.harness.db
    wait_for(lambda: db.get_harness_session(sid)["status"] == "completed"
             and not owner.app.state.harness.is_running(sid))
    resp = post_raw(owner, f"/harness/sessions/{sid}/fork",
                    '{"from_step": 1, "title": "fork ' + escape + '"}')
    assert_unicode_refusal(resp, "title")
    assert session_count(owner) == 1
    # The same fork with a good title goes through (the route itself works).
    good = owner.post(f"/harness/sessions/{sid}/fork", json={"from_step": 1, "title": "fork"})
    assert good.status_code == 201, good.text


@pytest.mark.parametrize("escape", [HIGH, LOW])
def test_cont1_a_message_with_a_lone_surrogate_is_422_and_queues_nothing(owner, escape):
    created = owner.post("/harness/sessions", json={"model": "scripted"})
    sid = created.json()["id"]
    resp = post_raw(owner, f"/harness/sessions/{sid}/messages",
                    '{"content": "fix it ' + escape + ' now"}')
    assert_unicode_refusal(resp, "content")
    db = owner.app.state.harness.db
    assert db.get_harness_session(sid)["status"] == "idle"
    assert db.list_harness_turns(sid) == []
    assert db.pending_harness_inbox(sid) == 0


def test_cont1_the_handler_is_app_wide_a_wrong_typed_value_elsewhere_is_422_too(owner):
    """Not only a str field: a value of the wrong type is echoed back in
    the 422 as well. Here a surrogate where the approval route expects a
    boolean, on a route that has nothing to do with the harness."""
    resp = post_raw(owner, "/approvals/apr_x", '{"approve": "yes' + HIGH + '"}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    errors = json.loads(resp.content)["detail"]
    assert errors[0]["loc"] == ["body", "approve"]
    assert errors[0]["input"] == "yes\ud83d"


# The bodies FastAPI's own handler could always encode must not change by a
# byte: clients (the dashboard, the bridge, scripts) read them. The one
# exception is a field that no request has: its value is left out (Phase 191).
VALID_BUT_REJECTED = [
    '{"title": "no model"}',                                       # missing field
    '{"model": "scripted", "title": "' + "é" * 201 + '"}',         # non-ASCII, too long
    '{"model": "scripted", "temperature": "hot"}',                 # wrong type
    '{"model": "', '[1, 2, 3]', 'null',                            # not an object / not JSON
    '{"model": "scripted", "workspace_kind": "laptop"}',           # literal_error with ctx
]


@pytest.mark.parametrize("body", VALID_BUT_REJECTED)
def test_cont1_every_encodable_422_body_is_exactly_fastapis_default(owner, body):
    plain = FastAPI()

    @plain.post("/harness/sessions")
    async def create(req: HarnessSessionCreate):          # FastAPI's own handler
        return {}

    raw = {"content": body.encode("utf-8"), "headers": {"Content-Type": "application/json"}}
    with TestClient(plain) as reference:
        expected = reference.post("/harness/sessions", **raw)
    got = owner.post("/harness/sessions", **raw)
    assert expected.status_code == 422
    assert (got.status_code, got.content) == (expected.status_code, expected.content)
    assert got.headers["content-type"] == expected.headers["content-type"]


def test_cont1_the_harness_bodies_refuse_a_lone_surrogate_before_the_runtime():
    """Pydantic's own str check is what makes the 422 possible; pin it, so
    a pydantic upgrade that let one through would fail here first."""
    from pydantic import ValidationError

    cases = [(HarnessSessionCreate, {"model": "m", "title": "a\ud83d"}),
             (HarnessSessionCreate, {"model": "m", "message": "a\udc80"}),
             (HarnessForkRequest, {"from_step": 0, "title": "a\ud83d"}),
             (HarnessMessageRequest, {"content": "a\udc80"})]
    for model, data in cases:
        with pytest.raises(ValidationError) as info:
            model.model_validate(data)
        assert info.value.errors()[0]["type"] == "string_unicode"


# == same class: other request values the backend could not answer or store =============
# Python's json reads NaN, Infinity and -Infinity in a request body, and
# integers of any size. JSON cannot write the first three back, and SQLite
# holds integers up to 2**63 - 1. Each of these made a harness route answer
# 500; one wrote a session row first and wedged the session list.


def strict_json(content: bytes):
    """json.loads that refuses NaN and Infinity, as a browser's JSON.parse
    does."""
    def refuse(token):
        raise ValueError(f"{token} is not JSON")
    return json.loads(content, parse_constant=refuse)


def wait_for(predicate, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s")
        time.sleep(0.02)


@pytest.mark.parametrize("field,token", [("spend_limit_usd", "Infinity"),
                                         ("spend_limit_usd", "NaN"),
                                         # valid JSON, read as Infinity
                                         ("spend_limit_usd", "1e400"),
                                         ("temperature", "NaN"),
                                         ("temperature", "-Infinity")])
def test_a_non_finite_number_is_422_with_strict_json_and_writes_nothing(owner, field, token):
    resp = post_raw(owner, "/harness/sessions", '{"model": "scripted", "' + field + '": ' + token + '}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    errors = strict_json(resp.content)["detail"]
    assert [e["loc"] for e in errors] == [["body", field]]
    # JSON has no way to write the value back: the echo is left out, never
    # replaced by a stand-in such as null or "NaN".
    assert "input" not in errors[0]
    assert session_count(owner) == 0
    assert owner.get("/harness/sessions").status_code == 200


def test_an_infinite_spend_limit_on_resume_is_422_and_the_session_stays_readable(owner, model):
    model.push(Reply(error="the server refused the request", status=400))
    created = owner.post("/harness/sessions", json={"model": "scripted", "message": "go"})
    sid = created.json()["id"]
    db = owner.app.state.harness.db
    wait_for(lambda: db.get_harness_session(sid)["status"] == "failed"
             and not owner.app.state.harness.is_running(sid))
    resp = post_raw(owner, f"/harness/sessions/{sid}/resume", '{"spend_limit_usd": Infinity}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    assert db.get_harness_session(sid)["spend_limit_usd"] is None
    assert db.get_harness_session(sid)["status"] == "failed"
    assert owner.get(f"/harness/sessions/{sid}").status_code == 200
    assert owner.get("/harness/sessions").status_code == 200


BIG = str(2 ** 63)        # one past the largest integer SQLite stores


def test_a_token_budget_past_what_the_database_holds_is_422(owner):
    resp = post_raw(owner, "/harness/sessions", '{"model": "scripted", "token_budget": ' + BIG + '}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    assert json.loads(resp.content)["detail"][0]["loc"] == ["body", "token_budget"]
    created = owner.post("/harness/sessions", json={"model": "scripted"})
    resp = post_raw(owner, f"/harness/sessions/{created.json()['id']}/resume",
                    '{"token_budget": ' + BIG + '}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    # The largest value the database holds is still accepted.
    ok = post_raw(owner, "/harness/sessions",
                  '{"model": "scripted", "token_budget": ' + str(2 ** 63 - 1) + '}')
    assert ok.status_code == 201, ok.text


@pytest.mark.parametrize("cursor", [BIG, str(10 ** 30)])
def test_an_event_cursor_past_every_event_id_reads_as_nothing_new(owner, cursor):
    """An event id is a SQLite row id, so no event is after 2**63 - 1: a
    larger cursor means exactly "nothing new", not a 500."""
    sid = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]
    resp = owner.get(f"/harness/sessions/{sid}/events",
                     params={"after": cursor, "stream": "false"})
    assert resp.status_code == 200, (resp.status_code, resp.text[:200])
    body = resp.json()
    assert body["events"] == [] and body["more"] is False
    resp = owner.get(f"/harness/sessions/{sid}/events",
                     params={"stream": "false"}, headers={"Last-Event-ID": cursor})
    assert resp.status_code == 200 and resp.json()["events"] == []


# SUPERSCRIPT TWO, and SUPERSCRIPT ONE then TWO, as a server reads the raw
# header bytes (latin-1): isdigit() says yes, int() says no.
@pytest.mark.parametrize("raw", [b"\xb2", b"\xb9\xb2"], ids=["sup2", "sup12"])
def test_a_last_event_id_that_is_not_a_plain_number_is_ignored(owner, raw):
    """Such a header was a 500. Not a plain ASCII number, it is now
    ignored, as any other malformed Last-Event-ID already was."""
    import httpx

    assert raw.decode("latin-1").isdigit()
    sid = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]

    async def fetch():
        # The TestClient re-encodes header values as UTF-8; ASGITransport
        # passes the raw bytes, as uvicorn does. Run on the app's own loop.
        transport = httpx.ASGITransport(app=owner.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            return await http.get(f"/harness/sessions/{sid}/events",
                                  params={"stream": "false"},
                                  headers=[(b"Authorization", f"Bearer {OWNER}".encode()),
                                           (b"Last-Event-ID", raw)])
    resp = owner.portal.call(fetch)
    assert resp.status_code == 200, (resp.status_code, resp.text[:200])
    assert [e["kind"] for e in resp.json()["events"]][:1] == ["session_status"]


# == conf18: what a build or test can undo =================================================


def _prompt(workspace: dict) -> str:
    return prompts.build_system_prompt(
        workspace=workspace, tool_mode="native",
        tool_names=["read_file", "edit_file", "run_shell", "verify_workspace"],
        pinned=[], project_brief=None, fallback_tools=None)


def test_conf18_docker_build_test_runs_unasked_with_or_without_checkpoints():
    """The behaviour the text must describe (owner decision 1, DESIGN
    20.5): in Docker a build or test never asks, checkpoints or not, while
    a file edit with no checkpoint always asks."""
    gated = frozenset({"shell_mutating", "shell_destructive"})
    for available in (True, False):
        assert required_class("run_shell", risk_level="build_test", sandbox="docker",
                              gated=gated, checkpoints_available=available) is None
    assert required_class("write_file", sandbox="docker", gated=gated,
                          checkpoints_available=False, path_covered=None) == "file_write"


def test_conf18_the_prompt_without_checkpoints_does_not_say_every_change_asks():
    docker = _prompt({"kind": "local", "root": "/r", "sandbox": "docker",
                      "checkpoints": False})
    old = ("This workspace has no git checkpoints, so file changes cannot be "
           "rolled back, and each one waits for approval.")
    assert old not in docker
    assert "cannot be rolled back" in docker
    # The model is told that a build or test still runs, and that what it
    # changes stays changed.
    assert ("Build and test commands still run without asking, and nothing "
            "they change can be undone.") in docker
    assert "File edits wait for approval." in docker
    # On this machine and on a GPU box no build runs unasked for that
    # reason, so the docker-only sentence is not said there.
    for workspace in ({"kind": "local", "root": "/r", "sandbox": "host", "checkpoints": False},
                      {"kind": "remote_gpu", "root": "/workspace/ephemeral/p",
                       "sandbox": "remote", "checkpoints": False}):
        text = _prompt(workspace)
        assert "cannot be rolled back" in text and "File edits wait for approval." in text
        assert "still run without asking" not in text


def test_conf18_the_prompt_with_checkpoints_names_what_a_rollback_cannot_restore():
    text = _prompt({"kind": "local", "root": "/r", "sandbox": "docker", "checkpoints": True})
    assert "saves a checkpoint of the workspace in git" in text
    assert "files git ignores" in text
    assert "\u2014" not in text


def test_conf18_the_guide_says_when_a_build_or_test_can_be_undone():
    guide = flat(GUIDE.read_text())
    assert ("Every build or test run is checkpointed first, so whatever it changes "
            "can be rolled back.") not in guide
    assert "nothing they change can be undone" in guide
    docker = guide.split("**With Docker**")[1].split("The model's own git commands")[0]
    assert "top level of a git repository" in docker
    assert "git-ignored" in docker
    assert "\u2014" not in GUIDE.read_text()
