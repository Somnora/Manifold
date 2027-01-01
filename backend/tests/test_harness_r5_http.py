"""Phase 119, review round 5: numbers and text a request can carry that the
database or strict JSON cannot hold.

The class: such a value was stored or echoed, so the request answered 500
AFTER its side effect, and a shared GET then answered 500 for everyone.
Round 4 closed it for the harness routes one field at a time; round 5
found it on five routes outside the harness. It is closed here at four
chokepoints, each with its own section below:

1. Intake. Every body model is a RequestModel (no NaN or Infinity in a
   float field, no number at any depth that SQLite or JSON cannot hold).
   A route that reads its JSON itself gets the same rule from the route
   class. Numbers in the URL are FiniteFloat or DbInt.
2. Guards. The orchestrator's and dispatcher's own checks refuse a number
   that is not finite, because Autopilot, the harness tools and autowake
   call them without HTTP (and NaN passes `x < minimum`).
3. Output. Every JSON answer the app writes goes through one response
   class that cannot fail to render.
4. A route sweep: every route, every poison, no 500 and no side effect.

The findings, by id (r5-result.json):
- conf15: POST /tasks with a NaN or 1e400 parameter queued the job,
  answered 500, and GET /tasks then failed for everyone.
- conf16: a NaN max_lifetime_seconds / max_active_seconds passed
  validation (a launch with no ceiling; the per-instance route removed an
  existing ceiling, answered 500 and audited "set to nans").
- conf17: an ASCII-digit Last-Event-ID longer than 4300 digits was a 500.
- conf18: the 422 fallback repeated the encode that had failed (a body
  that is neither UTF-8 nor JSON), and LaunchRejected and the other app
  handlers were not covered.
- conf19: PUT /preferences and POST /principals stored Infinity, answered
  500 and broke their shared GET, even after a restart.
- cont2: /audit and /notifications limit >= 2**63, files/recent hours=nan.

Everything runs against mocks: a ScriptedModel, the conftest's mock cloud
and a temp SQLite file. No network, no Docker, no SSH.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import HarnessSessionCreate
from tests.harness_support import (REPO_TEMPLATES_DIR, ScriptedModel, build_harness_app,
                                   isolate_home)

OWNER = "owner-token-for-r5-http"
BIG = 2 ** 63                 # one past the largest integer SQLite stores
SQLITE_MAX = 2 ** 63 - 1
A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}
SGLANG = {"template": "sglang-serve",
          "parameters": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"}}
JSON = {"Content-Type": "application/json"}


@pytest.fixture
def model():
    return ScriptedModel()


@pytest.fixture
def owner(tmp_path, monkeypatch, model):
    """The admin (the .env token) on the real app, auth on."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"},
                    raise_server_exceptions=False) as client:
        yield client


def post_raw(client: TestClient, url: str, body: str, method: str = "POST"):
    """Send a JSON text exactly as written. httpx's json= refuses NaN and a
    lone surrogate before sending, so it cannot make these requests."""
    return client.request(method, url, content=body.encode("ascii"), headers=JSON)


def strict_json(content: bytes):
    """json.loads that refuses NaN and Infinity, as a browser's JSON.parse
    does. Every answer must pass it."""
    def refuse(token):
        raise ValueError(f"{token} is not JSON")
    return json.loads(content, parse_constant=refuse)


def db_file(client: TestClient) -> str:
    return client.app.state.settings.db_path


def rows(client: TestClient, sql: str) -> list[tuple]:
    """Read the app's database file directly: what was really stored."""
    con = sqlite3.connect(db_file(client))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def launch_active(client: TestClient, **extra) -> tuple[str, str]:
    """(launch id, instance id) of a mock instance that has come up."""
    resp = client.post("/instances", json={**A10, **extra})
    assert resp.status_code == 202, resp.text
    launch_id = resp.json()["launch"]["id"]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        launch = client.get(f"/launches/{launch_id}").json()
        if launch["status"] == "active":
            return launch_id, launch["lambda_instance_id"]
        assert launch["status"] != "failed", launch
        time.sleep(0.02)
    raise AssertionError("the mock launch never became active")


# == conf15: a task parameter the queue cannot hold ========================================

# 1e400 is valid JSON; Python reads it as Infinity. "nan" and "inf" are
# plain strings that float() turns into the same thing.
NON_FINITE = ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]


# The words "nan" and "inf" are numbers to float(), so a number or integer
# parameter refuses them too. A string parameter may hold the word nan.
WORDS = ['"nan"', '"inf"', '"-Infinity"']
BAD_PARAMETERS = ([("mem_fraction_static", token) for token in NON_FINITE + WORDS]    # number
                  + [("port", token) for token in NON_FINITE + WORDS]                 # integer
                  + [("model_id", token) for token in NON_FINITE])                    # string


@pytest.mark.parametrize("param,token", BAD_PARAMETERS)
def test_conf15_a_task_parameter_that_is_not_finite_is_422_and_queues_nothing(
        owner, param, token):
    params = dict(SGLANG["parameters"])
    text = json.dumps({"template": "sglang-serve", "parameters": {**params, param: "@@"}})
    for _ in range(2):                    # a client that retries on 500
        resp = post_raw(owner, "/tasks", text.replace('"@@"', token))
        assert resp.status_code == 422, (resp.status_code, resp.text[:300])
        strict_json(resp.content)
    assert rows(owner, "SELECT COUNT(*) FROM tasks") == [(0,)]
    # The shared list every viewer reads still answers.
    listing = owner.get("/tasks")
    assert listing.status_code == 200 and listing.json()["tasks"] == []


def test_conf15_coerce_parameters_refuses_non_finite_numbers_for_every_caller():
    """The harness's run_job tool, chat tools and the dispatcher's re-check
    call coerce_parameters without HTTP, so the rule lives there."""
    from app.dispatcher import ParameterError, coerce_parameters
    from app.templates import load_templates

    template = load_templates(REPO_TEMPLATES_DIR)[0]["sglang-serve"]
    good = {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"}
    assert coerce_parameters(template, {**good, "mem_fraction_static": 0.5})[
        "mem_fraction_static"] == 0.5
    for bad in (float("nan"), float("inf"), float("-inf"), "nan", "inf", 10 ** 400):
        with pytest.raises(ParameterError):
            coerce_parameters(template, {**good, "mem_fraction_static": bad})
    for bad in (float("nan"), float("inf"), "1e400"):
        with pytest.raises(ParameterError):
            coerce_parameters(template, {**good, "port": bad})
    # A NaN where a string is declared would be stored as the float it is
    # (callers store the raw values), so it is refused too.
    with pytest.raises(ParameterError):
        coerce_parameters(template, {"model_id": float("nan")})


def test_conf15_a_task_row_an_older_build_stored_with_nan_no_longer_breaks_the_list(owner):
    """Rows written before this fix may hold NaN. The list must answer: the
    value JSON cannot write is left out, never replaced by a stand-in."""
    task_id = owner.post("/tasks", json=SGLANG).json()["task"]["id"]
    con = sqlite3.connect(db_file(owner))
    con.execute("UPDATE tasks SET parameters = ? WHERE id = ?",
                ('{"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "mem_fraction_static": NaN}',
                 task_id))
    con.commit()
    con.close()
    for url in ("/tasks", f"/tasks/{task_id}"):
        resp = owner.get(url)
        assert resp.status_code == 200, (url, resp.status_code, resp.text[:200])
        body = strict_json(resp.content)
        task = body["tasks"][0] if "tasks" in body else body
        assert task["parameters"] == {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"}


# == conf16: a ceiling that is not a number is no ceiling ===================================


def test_conf16_the_ceiling_validators_refuse_a_number_that_is_not_finite(tmp_path):
    from app.orchestrator import (LaunchRejected, idle_timeout_within_bounds,
                                  validate_max_active, validate_max_lifetime)
    from tests.conftest import make_settings

    settings = make_settings(tmp_path)
    for check in (validate_max_lifetime, validate_max_active, idle_timeout_within_bounds):
        assert check(settings, None) is None
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(LaunchRejected) as refused:
                check(settings, bad)
            assert refused.value.status_code == 400
            assert "finite" in refused.value.detail
    assert validate_max_lifetime(settings, 7200) == 7200.0
    assert validate_max_active(settings, 7200) == 7200.0
    # In range it is returned; out of range it is clamped, as before.
    assert idle_timeout_within_bounds(settings, 1800) == 1800
    assert idle_timeout_within_bounds(settings, 1) == settings.idle.timeout_min_seconds
    assert idle_timeout_within_bounds(settings, 1e12) == settings.idle.timeout_max_seconds


@pytest.mark.parametrize("field", ["max_lifetime_seconds", "max_active_seconds",
                                   "idle_timeout_seconds"])
@pytest.mark.parametrize("token", NON_FINITE + ['"nan"'])
def test_conf16_a_launch_with_a_non_finite_bound_is_refused_and_launches_nothing(
        owner, field, token):
    resp = post_raw(owner, "/instances", json.dumps({**A10, field: "@@"}).replace('"@@"', token))
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    assert strict_json(resp.content)["detail"][0]["loc"] == ["body", field]
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]


def test_conf16_the_orchestrator_refuses_a_nan_ceiling_without_http(owner):
    """Autopilot, autowake and the deploy path call request_launch directly."""
    from app.orchestrator import LaunchRejected

    orchestrator = owner.app.state.orchestrator
    for field in ("max_lifetime_seconds", "max_active_seconds", "idle_timeout_seconds"):
        async def launch():
            return await orchestrator.request_launch(
                instance_type=A10["instance_type"], region=A10["region"],
                filesystem=A10["filesystem"], **{field: float("nan")})
        with pytest.raises(LaunchRejected) as refused:
            owner.portal.call(launch)
        assert "finite" in refused.value.detail, refused.value.detail
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]


@pytest.mark.parametrize("token", NON_FINITE)
def test_conf16_a_non_finite_max_lifetime_leaves_the_existing_ceiling_in_place(owner, token):
    launch_id, instance_id = launch_active(owner)
    url = f"/instances/{instance_id}/max-lifetime"
    assert owner.post(url, json={"max_lifetime_seconds": 7200}).status_code == 200
    audits = rows(owner, "SELECT COUNT(*) FROM audit_log WHERE action = 'max_lifetime_update'")

    resp = post_raw(owner, url, '{"max_lifetime_seconds": ' + token + '}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    strict_json(resp.content)
    assert owner.get(f"/launches/{launch_id}").json()["max_lifetime_seconds"] == 7200.0
    assert rows(owner, "SELECT COUNT(*) FROM audit_log WHERE action = 'max_lifetime_update'"
                ) == audits


@pytest.mark.parametrize("token", NON_FINITE)
def test_conf16_a_non_finite_idle_timeout_is_refused_and_changes_nothing(owner, token):
    launch_id, instance_id = launch_active(owner, idle_timeout_seconds=1800)
    resp = post_raw(owner, f"/instances/{instance_id}/idle-timeout",
                    '{"idle_timeout_seconds": ' + token + '}')
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    assert owner.get(f"/launches/{launch_id}").json()["idle_timeout_seconds"] == 1800.0
    assert rows(owner, "SELECT COUNT(*) FROM audit_log WHERE action = 'idle_timeout_update'"
                ) == [(0,)]


# == conf17: a Last-Event-ID too long for int() ============================================


@pytest.mark.parametrize("digits", [19, 20, 4300, 4301, 6000])
@pytest.mark.parametrize("stream", ["false", "true"])
def test_conf17_a_last_event_id_of_any_length_is_clamped_not_a_500(owner, digits, stream):
    """Python refuses int() of more than 4300 digits. A cursor that long is
    past every event id, so it means "nothing new", like 2**63."""
    sid = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]
    resp = owner.get(f"/harness/sessions/{sid}/events",
                     params={"stream": stream, "wait_seconds": 0, "max_seconds": 0},
                     headers={"Last-Event-ID": "9" * digits})
    assert resp.status_code == 200, (resp.status_code, resp.text[:200])
    if stream == "false":
        body = resp.json()
        assert body["events"] == []
        assert body["next_after"] == SQLITE_MAX
    else:
        assert f"after={SQLITE_MAX}" in resp.text


def test_conf17_leading_zeros_do_not_make_a_small_cursor_a_large_one(owner):
    sid = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]
    resp = owner.get(f"/harness/sessions/{sid}/events", params={"stream": "false"},
                     headers={"Last-Event-ID": "0" * 5000})
    assert resp.status_code == 200, (resp.status_code, resp.text[:200])
    assert [e["kind"] for e in resp.json()["events"]][:1] == ["session_status"]


# == conf18: every refusal can be written ===================================================

NOT_UTF8 = b"\xff\xfe"
BODY_ROUTES = ["/harness/sessions", "/tasks", "/instances", "/principals"]


@pytest.mark.parametrize("content_type", ["text/plain", None, "application/octet-stream",
                                          "application/x-www-form-urlencoded",
                                          "application/json"])
@pytest.mark.parametrize("url", BODY_ROUTES)
def test_conf18_a_body_that_is_not_utf8_is_a_422_on_every_body_route(owner, url, content_type):
    headers = {"Content-Type": content_type} if content_type else {}
    resp = owner.post(url, content=NOT_UTF8, headers=headers)
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    errors = strict_json(resp.content)["detail"]
    # The bytes cannot be written back, so the echo is left out.
    assert "input" not in errors[0] or errors[0]["input"] in ({}, None)
    assert rows(owner, "SELECT COUNT(*) FROM harness_sessions") == [(0,)]
    assert rows(owner, "SELECT COUNT(*) FROM tasks") == [(0,)]


def test_conf18_a_readable_non_json_body_is_still_fastapis_own_422(owner):
    """The control: a text/plain body that IS UTF-8 was always answerable,
    and its answer does not change by a byte."""
    plain = FastAPI()

    @plain.post("/harness/sessions")
    async def create(req: HarnessSessionCreate):
        return {}

    raw = {"content": b"hello", "headers": {"Content-Type": "text/plain"}}
    with TestClient(plain) as reference:
        expected = reference.post("/harness/sessions", **raw)
    got = owner.post("/harness/sessions", **raw)
    assert expected.status_code == 422
    assert (got.status_code, got.content) == (422, expected.content)


SURROGATE = "\\ud83d"


@pytest.mark.parametrize("field", ["instance_type", "provider", "connection_mode",
                                   "region", "filesystem"])
def test_conf18_a_launch_refusal_that_quotes_a_lone_surrogate_is_written(owner, field):
    text = json.dumps({**A10, field: "gpu@@"}).replace("@@", SURROGATE)
    resp = post_raw(owner, "/instances", text)
    assert 400 <= resp.status_code < 500, (resp.status_code, resp.text[:200])
    strict_json(resp.content)
    resp.content.decode("utf-8")
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]


def test_conf18_every_json_error_handler_uses_the_writer_that_cannot_fail():
    """One writer for every refusal: a handler that builds a plain
    JSONResponse can fail to render what it quotes. Read from the source,
    so a handler added later is held to the same rule."""
    import ast

    source = (Path(__file__).resolve().parents[1] / "app" / "main.py").read_text()
    plain = [node.lineno for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == "JSONResponse"]
    assert plain == [], f"main.py builds a plain JSONResponse at lines {plain}"


def test_conf18_the_writer_cannot_fail():
    from app.main import SafeJSONResponse

    # What could be written is written exactly as Starlette writes it.
    from fastapi.responses import JSONResponse
    for content in ({"detail": "café"}, {"a": [1, 2.5, None, True]}, [], "x", None):
        assert SafeJSONResponse(content).body == JSONResponse(content).body

    hostile = {
        "detail": "gpu\ud83d",                       # a lone surrogate
        "nan": float("nan"), "inf": float("inf"),      # not JSON
        "list": [1.0, float("nan"), 3.0],
        "bytes": b"\xff\xfe", "set": {1, 2}, "object": object(),
        "nested": {"ok": 1, "bad": float("-inf"), "deeper": [{"x": float("nan"), "y": 2}]},
        7: "a key that is not a string",
    }
    body = strict_json(SafeJSONResponse(hostile).body)
    assert body["detail"] == "gpu\ud83d"
    # Absent, never a stand-in: the keys JSON cannot write are left out.
    assert "nan" not in body and "inf" not in body and "bytes" not in body
    assert "set" not in body and "object" not in body
    # In a list a missing item would shift the others, so it is null.
    assert body["list"] == [1.0, None, 3.0]
    assert body["nested"] == {"ok": 1, "deeper": [{"y": 2}]}
    assert body["7"] == "a key that is not a string"

    # A validation error loses its whole `input` (a partial echo would
    # show something the caller did not send), then its `ctx`.
    errors = {"detail": [{"type": "t", "loc": ["body"], "msg": "m",
                          "input": {"keep": 1, "x": float("nan")}, "ctx": {"limit": 3}}]}
    assert strict_json(SafeJSONResponse(errors).body)["detail"] == [
        {"type": "t", "loc": ["body"], "msg": "m", "ctx": {"limit": 3}}]

    # An integer Python refuses to print (more than 4300 digits), as a
    # value and as a key.
    huge = 10 ** 5000
    assert strict_json(SafeJSONResponse({"n": huge, huge: 1, "list": [huge], "ok": 2 ** 70}
                                        ).body) == {"list": [None], "ok": 2 ** 70}

    # Nesting past what Python's json writes does not raise either.
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    strict_json(SafeJSONResponse({"detail": "too deep", "value": deep}).body)


# == conf19: settings that were stored and then broke their own GET ========================


@pytest.mark.parametrize("section,key", [("guardrails", "max_hourly_spend_usd"),
                                         ("guardrails", "monthly_budget_usd"),
                                         ("guardrails", "max_concurrent_instances"),
                                         ("data_safety", "max_local_gib")])
@pytest.mark.parametrize("token", NON_FINITE)
def test_conf19_a_non_finite_preference_is_422_and_stores_nothing(owner, section, key, token):
    before = owner.get("/preferences").json()
    resp = post_raw(owner, "/preferences", '{"%s": {"%s": %s}}' % (section, key, token), "PUT")
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    strict_json(resp.content)
    after = owner.get("/preferences")
    assert after.status_code == 200 and after.json() == before
    assert rows(owner, "SELECT COUNT(*) FROM preferences") == [(0,)]


def test_conf19_preferences_coerce_keeps_the_current_value_for_a_non_finite_number():
    """Direct callers and a row an older build stored: Infinity or NaN is
    garbage like any other, so the current value is kept."""
    from app.preferences import Preferences, preferences_from_dict

    base = Preferences()
    for bad in (float("inf"), float("-inf"), float("nan"), "inf", "nan", "1e400"):
        got = preferences_from_dict(base, {
            "guardrails": {"max_hourly_spend_usd": bad, "max_concurrent_instances": bad,
                           "monthly_budget_usd": bad},
            "data_safety": {"max_local_gib": bad}})
        assert got == base, bad
    # An integer too large to be a float at all (float() raises
    # OverflowError) is garbage for a float field too.
    got = preferences_from_dict(base, {"guardrails": {"max_hourly_spend_usd": 10 ** 400},
                                       "data_safety": {"max_local_gib": 10 ** 400}})
    assert got == base
    kept = preferences_from_dict(base, {"guardrails": {"max_hourly_spend_usd": 12.5}})
    assert kept.guardrails.max_hourly_spend_usd == 12.5


def test_conf19_a_stored_infinite_preference_heals_and_launches_still_work(tmp_path, monkeypatch,
                                                                         model):
    """A database an older build wrote Infinity into: GET /preferences must
    answer after a restart, and the budget guard must not crash."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}
    with TestClient(application, headers=headers, raise_server_exceptions=False) as client:
        assert client.put("/preferences", json={
            "guardrails": {"max_hourly_spend_usd": 9.0}}).status_code == 200
        con = sqlite3.connect(db_file(client))
        (key, value), = con.execute("SELECT key, value FROM preferences").fetchall()
        assert '"max_hourly_spend_usd": 9.0' in value
        con.execute("UPDATE preferences SET value = ? WHERE key = ?",
                    (value.replace('"max_hourly_spend_usd": 9.0',
                                   '"max_hourly_spend_usd": Infinity'), key))
        con.commit()
        con.close()
    restarted = build_harness_app(tmp_path, model, api_token=OWNER)
    with TestClient(restarted, headers=headers, raise_server_exceptions=False) as client:
        resp = client.get("/preferences")
        assert resp.status_code == 200, (resp.status_code, resp.text[:200])
        prefs = strict_json(resp.content)["preferences"]
        # The value that could not be read is not used: the default applies.
        assert prefs["guardrails"]["max_hourly_spend_usd"] == 0.0
        assert client.post("/instances", json=A10).status_code == 202


@pytest.mark.parametrize("token", NON_FINITE + ['"inf"', '"nan"'])
def test_conf19_a_principal_with_a_non_finite_ceiling_is_422_and_not_created(owner, token):
    resp = post_raw(owner, "/principals",
                    '{"name": "ci-bot", "role": "operator", "max_hourly_spend_usd": %s}' % token)
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    strict_json(resp.content)
    assert rows(owner, "SELECT COUNT(*) FROM api_principals") == [(0,)]
    listing = owner.get("/principals")
    assert listing.status_code == 200 and listing.json()["principals"] == []
    # The name is still free: the one-time token was not lost to a 500.
    created = owner.post("/principals", json={"name": "ci-bot", "role": "operator",
                                              "max_hourly_spend_usd": 2.5})
    assert created.status_code == 201 and created.json()["token"]


def test_conf19_a_stored_infinite_ceiling_is_listed_and_refuses_launches(owner):
    """A principal row an older build stored with an infinite ceiling: the
    list answers (the number JSON cannot write is absent), and the budget
    guard refuses with a sentence instead of crashing."""
    created = owner.post("/principals", json={"name": "old-bot", "role": "operator",
                                              "max_hourly_spend_usd": 2.5})
    token = created.json()["token"]
    con = sqlite3.connect(db_file(owner))
    con.execute("UPDATE api_principals SET max_hourly_spend_usd = 9e999 WHERE name = 'old-bot'")
    con.commit()
    assert con.execute("SELECT max_hourly_spend_usd FROM api_principals").fetchall() == [
        (math.inf,)]
    con.close()

    listing = owner.get("/principals")
    assert listing.status_code == 200, (listing.status_code, listing.text[:200])
    (row,) = strict_json(listing.content)["principals"]
    assert row["name"] == "old-bot" and "max_hourly_spend_usd" not in row

    resp = owner.post("/instances", json=A10, headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 409, (resp.status_code, resp.text[:300])
    assert "not a usable dollar amount" in resp.json()["detail"]
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]
    # The owner is not bound by that row and can still launch.
    assert owner.post("/instances", json=A10).status_code == 202


# == the same class, beyond the assigned findings ============================================


@pytest.mark.parametrize("amount", ["1e308", "1.7e307"])
def test_a_spend_limit_too_large_to_count_in_cents_is_a_refusal_not_a_crash(owner, amount):
    """A finite number can still be unusable: 1e308 dollars times 100 is
    float infinity, and round() of that raised OverflowError inside the
    budget guard (every launch and every planning route answered 500)."""
    saved = post_raw(owner, "/preferences",
                     '{"guardrails": {"max_hourly_spend_usd": %s}}' % amount, "PUT")
    assert saved.status_code == 200, saved.text[:200]
    resp = owner.post("/instances", json=A10)
    assert resp.status_code == 409, (resp.status_code, resp.text[:300])
    assert "not a usable dollar amount" in resp.json()["detail"]
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]
    # Planning is advice: it answers, and says why nothing can launch.
    options = owner.get("/launch-options")
    assert options.status_code == 200, (options.status_code, options.text[:300])
    # A usable limit puts everything back.
    assert owner.put("/preferences", json={
        "guardrails": {"max_hourly_spend_usd": 9.0}}).status_code == 200
    assert owner.post("/instances", json=A10).status_code == 202


def test_a_principal_ceiling_too_large_to_count_in_cents_is_refused_by_the_guard(owner):
    created = owner.post("/principals", json={"name": "big-bot", "role": "operator",
                                              "max_hourly_spend_usd": 1e308})
    assert created.status_code == 201, created.text[:200]
    as_bot = {"Authorization": f"Bearer {created.json()['token']}"}
    resp = owner.post("/instances", json=A10, headers=as_bot)
    assert resp.status_code == 409, (resp.status_code, resp.text[:300])
    assert "not a usable dollar amount" in resp.json()["detail"]
    assert owner.get("/launch-options", headers=as_bot).status_code == 200
    assert rows(owner, "SELECT COUNT(*) FROM launches") == [(0,)]


def test_a_local_rescue_budget_too_large_for_an_integer_does_not_stop_a_termination(owner):
    """max_local_gib 1e300 times the bytes in a GiB is float infinity, and
    int() of it raised in the middle of the rescue: the instance could
    not be terminated without force."""
    assert post_raw(owner, "/preferences", '{"data_safety": {"max_local_gib": 1e300, '
                    '"to_local": true}}', "PUT").status_code == 200
    _launch_id, instance_id = launch_active(owner)
    resp = owner.delete(f"/instances/{instance_id}")
    assert resp.status_code < 500, (resp.status_code, resp.text[:300])


@pytest.mark.parametrize("url", ["/settings/lambda-key", "/settings/shadeform-key"])
@pytest.mark.parametrize("key", [r"cl\u00e9-s3cr3t", r"line\ns3cr3t", r"x\ud83d-s3cr3t",
                                 r"tab\ts3cr3t"])
def test_an_api_key_that_cannot_travel_in_a_header_is_422_and_saves_nothing(
        owner, no_network, url, key):
    """A cloud key goes into an HTTP header, which holds printable ASCII
    only. A key with any other character failed while the request to the
    cloud was being built: a 500, and for a line break a second line in
    .env. Refused before the key is used or written."""
    env_file = Path(db_file(owner)).parent / ".env"
    before = env_file.read_bytes() if env_file.exists() else None
    resp = post_raw(owner, url, '{"api_key": "%s"}' % key)
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    body = resp.content.decode("utf-8")
    # The answer never repeats the key.
    assert "s3cr3t" not in body
    assert (env_file.read_bytes() if env_file.exists() else None) == before


@pytest.mark.parametrize("url,body", [
    ("/settings/gcp-config", '{"project_id": "proj\\nINJECTED_KEY=1"}'),
    ("/settings/gcp-config", '{"project_id": "proj", "default_zone": "z\\rINJECTED_KEY=1"}'),
    ("/settings/s3-keys", '{"access_key_id": "AKIA1234", '
                          '"secret_access_key": "s3cr3t-s3cr3t\\nINJECTED_KEY=1"}'),
    ("/settings/s3-keys", '{"access_key_id": "AKIA\\nINJECTED_KEY=1", '
                          '"secret_access_key": "s3cr3t-s3cr3t"}'),
])
def test_a_setting_with_a_line_break_is_422_and_never_reaches_the_env_file(
        tmp_path, monkeypatch, model, no_network, url, body):
    """.env holds one KEY=value per line and the writer writes a value as
    it is, so a value with a line break wrote a second line: another key,
    read at the next start. Mock mode, where the S3 keys are saved without
    being tried against a filesystem first."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER, mock=True)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"},
                    raise_server_exceptions=False) as client:
        env_file = Path(db_file(client)).parent / ".env"
        before = env_file.read_bytes() if env_file.exists() else None
        resp = post_raw(client, url, body)
        assert resp.status_code == 422, (resp.status_code, resp.text[:300])
        assert "s3cr3t" not in resp.text
        assert (env_file.read_bytes() if env_file.exists() else None) == before


PLAIN_STR_FIELDS = [
    ("/watches", {"instance_type": "gpu_1x_a10", "region": "@@"}),
    ("/watches", {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "@@"}),
    ("/audit/agent", {"tool": "@@"}),
    ("/audit/agent", {"tool": "t", "args": {"deep": [{"k": "@@"}]}}),
    ("/notifications/read", {"ids": ["@@"]}),
    ("/instances", {**A10, "instance_type": "@@"}),
    ("/instances", {**A10, "provider": "@@"}),
    ("/harness/sessions", {"model": "scripted", "gated_classes": ["@@"]}),
]


@pytest.mark.parametrize("url,body", PLAIN_STR_FIELDS)
def test_a_lone_surrogate_in_any_text_of_a_body_is_one_422_and_stores_nothing(owner, url, body):
    """Pydantic refuses a lone surrogate only in a str field with a
    max_length. In a plain str, a list item or free-form JSON it reached
    the handler, and SQLite's UTF-8 encode failed there (a 500). Every
    body model now refuses it with the sentence POST /tasks always used."""
    from app.run_capsules import UNSTORABLE_TEXT

    before = state_digest(db_file(owner))
    resp = post_raw(owner, url, json.dumps(body).replace("@@", "x" + SURROGATE))
    assert resp.status_code == 422, (resp.status_code, resp.text[:300])
    assert resp.json() == {"detail": UNSTORABLE_TEXT}
    assert state_digest(db_file(owner)) == before


def test_the_text_refusal_is_the_sentence_the_task_routes_already_use():
    from app.db import LONE_SURROGATE
    from app.run_capsules import UNSTORABLE_TEXT

    assert f"the request contains {LONE_SURROGATE}" == UNSTORABLE_TEXT


def test_free_form_json_keeps_an_integer_of_any_size(owner):
    """Only what cannot be kept is refused. Free-form JSON is stored as
    JSON text, which holds any integer: the audit row of an agent call
    whose argument was a huge number must not be lost over it."""
    huge = 2 ** 70
    resp = owner.post("/audit/agent", json={"tool": "download_file",
                                            "args": {"offset": huge}, "note": "", "result": "ok"})
    assert resp.status_code == 201, (resp.status_code, resp.text[:200])
    entries = owner.get("/audit").json()["entries"]
    assert any(str(huge) in entry["detail"] for entry in entries), entries[:3]


def test_the_gateway_passes_on_an_integer_of_any_size_and_refuses_what_json_cannot_say(owner):
    """A tool's JSON schema may hold a bound such as 2**64 - 1. The /v1
    routes relay the body, so that is not theirs to refuse; NaN and 1e400
    are, because no JSON writer could send them on."""
    def chat(extra: str):
        return post_raw(owner, "/v1/chat/completions",
                        '{"model": "m", "messages": [{"role": "user", "content": "hi"}], '
                        '"tools": [{"type": "function", "function": {"name": "f", "parameters": '
                        '{"type": "object", "properties": {"n": {"type": "integer", %s}}}}}]}'
                        % extra)

    relayed = chat('"maximum": 18446744073709551615')
    # No model named "m" is served in this app, and that is the gateway's
    # answer: the body itself was read and accepted.
    assert relayed.status_code != 500
    assert relayed.json()["error"]["code"] not in ("invalid_json", "internal_error"), (
        relayed.text[:300])
    for bad in ('"maximum": NaN', '"maximum": 1e400', '"minimum": -Infinity'):
        refused = chat(bad)
        assert refused.status_code == 400, (bad, refused.status_code, refused.text[:200])
        assert refused.json()["error"]["code"] == "invalid_json"


def test_a_task_stream_polls_at_a_bounded_pace_whatever_is_asked():
    """poll_interval=0 or a negative number was a loop with no pause (a
    whole CPU until the client left); 1e300 was a stream that never spoke."""
    from app.main import stream_poll_seconds

    assert stream_poll_seconds(0.2) == 0.2
    assert stream_poll_seconds(0) == 0.05
    assert stream_poll_seconds(-5) == 0.05
    assert stream_poll_seconds(1e300) == 5.0


@pytest.mark.parametrize("path", ["logs/stream", "events/stream"])
@pytest.mark.parametrize("pace", ["0", "-1", "1e300", str(BIG)])
def test_a_task_stream_with_any_finite_pace_ends_when_the_task_has(owner, path, pace):
    task_id = owner.post("/tasks", json=SGLANG).json()["task"]["id"]
    assert owner.post(f"/tasks/{task_id}/cancel").status_code == 200
    resp = owner.get(f"/tasks/{task_id}/{path}", params={"poll_interval": pace})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")


def test_the_writer_says_once_that_it_fell_back(caplog):
    """A row an older build stored with NaN is re-read on every poll of
    its list: one warning, then debug lines, so the log stays readable."""
    import logging

    from app.main import SafeJSONResponse

    SafeJSONResponse._fallback_logged = False
    with caplog.at_level(logging.DEBUG, logger="manifold.safe_json"):
        for _ in range(3):
            SafeJSONResponse({"x": float("nan")})
    levels = [record.levelname for record in caplog.records
              if "could not be written" in record.getMessage()]
    assert levels == ["WARNING", "DEBUG", "DEBUG"]


# == cont0: what a read-only walk shows of .git, and what the guide says about it ============
# The coordinator's decision: `find .`, `ls -aR`, `tree -a` and `du -a` stay
# on the read-only list at a repository root (making them ask would gut the
# list in every git repository), and what they print of .git is names, never
# contents. The guide used to promise more than that.

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "agent-harness.md"


@pytest.mark.asyncio
async def test_cont0_a_walk_from_the_root_prints_git_names_unasked_and_never_contents(
        tmp_path, monkeypatch):
    from app.harness.tools import ToolRegistry
    from app.harness.workspace import LocalWorkspaceAdapter
    from tests.harness_support import make_git_repo, make_tool_context, tool_call

    isolate_home(monkeypatch, tmp_path)
    root = make_git_repo(tmp_path / "repo", {"README.md": "hi\n", "src/app.py": "x = 1\n"})
    (root / ".git" / "NAME_CANARY").write_text("CONTENT_CANARY\n")
    adapter = LocalWorkspaceAdapter(root)
    registry = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False,
                                        mcp_specs=[], checkpoints_available=True)

    async def shell(command: str):
        ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch")
        prepared = await registry.prepare(tool_call("run_shell", {"command": command}), ctx)
        asks = prepared.error is not None or prepared.approval_class is not None
        return asks, (None if asks else (await registry.execute(prepared, ctx)).text)

    for walk in ("find .", "ls -aR", "du -a"):
        asks, output = await shell(walk)
        assert not asks, walk
        assert "NAME_CANARY" in output, walk            # a name inside .git
        assert "CONTENT_CANARY" not in output, walk     # never what a file holds
    # A path the command NAMES inside .git asks, whatever the tool.
    for named in ("ls .git", "find .git", "cat .git/NAME_CANARY", "printf '%s\\n' .git/*"):
        asks, _ = await shell(named)
        assert asks, named


def test_cont0_the_guide_says_what_a_walk_shows_of_git():
    text = " ".join(GUIDE.read_text().split())
    assert "only when every path they read is inside the workspace and outside `.git`" not in text
    assert "only when every path the command names is inside the workspace" in text
    assert ("`find .`, `ls -aR`, `tree -a` and `du -a` started at the workspace root run "
            "without asking") in text
    assert "never the contents of a file in one" in text
    # The "never lists" promise is about Manifold's own tools, and says so.
    assert "Manifold never lists, searches, reads" not in text
    assert "Manifold's own file tools" in text


def test_the_guide_says_what_every_request_body_refuses():
    text = " ".join(GUIDE.read_text().split())
    assert "in this body and in every other request body of the backend" in text
    assert "a number that is NaN or infinite" in text
    assert "\u2014" not in GUIDE.read_text()             # the no-em-dash rule


# == cont2: numbers in the URL ==============================================================


@pytest.mark.parametrize("url", ["/audit", "/notifications", "/worklog", "/run-capsules",
                                 "/gateway/metrics", "/spend/series", "/spend/breakdown"])
@pytest.mark.parametrize("value", [str(BIG), str(-BIG - 1), str(10 ** 30), "9" * 5000])
def test_cont2_an_integer_in_the_url_that_sqlite_cannot_hold_is_422(owner, url, value):
    name = "days" if url.startswith("/spend") else "limit"
    resp = owner.get(url, params={name: value})
    assert resp.status_code == 422, (url, resp.status_code, resp.text[:200])
    assert strict_json(resp.content)["detail"][0]["loc"] == ["query", name]


def test_cont2_the_largest_integer_sqlite_holds_is_still_accepted(owner):
    for url in ("/audit", "/notifications"):
        assert owner.get(url, params={"limit": str(SQLITE_MAX)}).status_code == 200


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "NaN", "Infinity"])
def test_cont2_recent_files_hours_must_be_a_finite_number(owner, value):
    _launch_id, instance_id = launch_active(owner)
    url = f"/instances/{instance_id}/files/recent"
    assert owner.get(url, params={"hours": "24"}).status_code == 200
    resp = owner.get(url, params={"hours": value})
    assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    assert strict_json(resp.content)["detail"][0]["loc"] == ["query", "hours"]


# == the structure: every route is under the rule ===========================================
# These read the built app, so a route or a body model added later that
# forgets the rule fails here, before a reviewer finds it.


def api_routes(app):
    from fastapi.routing import APIRoute
    return [route for route in app.routes if isinstance(route, APIRoute)]


def flat(route):
    from fastapi.dependencies.utils import get_flat_dependant
    return get_flat_dependant(route.dependant)


def test_every_route_of_the_app_is_a_manifold_route(owner):
    from fastapi.routing import APIWebSocketRoute
    from starlette.routing import Mount

    from app.main import ManifoldRoute

    other = [route for route in owner.app.routes if not isinstance(route, ManifoldRoute)]
    # FastAPI's own documentation pages, the three WebSockets (a terminal
    # and a metrics feed: no JSON answer, nothing stored from a message)
    # and the mount of the exported dashboard.
    assert sorted(getattr(r, "path", "") for r in other
                  if not isinstance(r, (APIWebSocketRoute, Mount))) == [
        "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"]
    assert len(api_routes(owner.app)) > 140         # the gateway's routes too
    assert any(r.path == "/v1/chat/completions" for r in api_routes(owner.app))


def test_every_request_body_model_is_a_request_model(owner):
    from pydantic import BaseModel

    from app.main import RequestModel

    plain = []
    for route in api_routes(owner.app):
        for param in flat(route).body_params:
            annotation = param.field_info.annotation
            for choice in getattr(annotation, "__args__", (annotation,)):
                if (isinstance(choice, type) and issubclass(choice, BaseModel)
                        and not issubclass(choice, RequestModel)):
                    plain.append((route.path, choice.__name__))
    assert plain == []


def test_a_request_model_refuses_what_cannot_be_kept_at_any_depth():
    from fastapi import HTTPException
    from pydantic import ValidationError

    from app.main import (AgentAuditRequest, CreateVolumeRequest, PreferencesPatch,
                          PrincipalRequest, TaskRequest)

    def refusal(model, data) -> str:
        with pytest.raises(HTTPException) as refused:
            model.model_validate(data)
        assert refused.value.status_code == 422
        return refused.value.detail

    # Free-form JSON: a number that is not finite, or a lone surrogate,
    # at any depth, as a value or as a key.
    for bad in (float("nan"), float("inf"), float("-inf")):
        for model, data in [
                (TaskRequest, {"template": "t", "parameters": {"a": {"b": [1, bad]}}}),
                (TaskRequest, {"template": "t", "input_artifacts": [{"size": bad}]}),
                (PreferencesPatch, {"guardrails": {"max_hourly_spend_usd": bad}}),
                (AgentAuditRequest, {"tool": "t", "args": {"x": (bad,)}})]:
            assert "not finite" in refusal(model, data)
    for model, data in [
            (TaskRequest, {"template": "t\ud83d"}),
            (TaskRequest, {"template": "t", "parameters": {"a": ["x\udc80"]}}),
            (TaskRequest, {"template": "t", "parameters": {"k\ud83d": 1}}),
            (AgentAuditRequest, {"tool": "t", "args": {"x": {"y": "\ud800"}}})]:
        assert "lone surrogate" in refusal(model, data)
    # An integer FIELD must fit SQLite's 64 bits.
    for bad in (BIG, -BIG - 1, 10 ** 30):
        assert "64-bit" in refusal(
            CreateVolumeRequest, {"name": "v", "zone": "z", "size_gb": bad})
    # A float FIELD is pydantic's own error, which names the field, and it
    # refuses the strings float() reads.
    for bad in (float("nan"), float("inf"), "nan", "inf", "-inf", "1e400"):
        with pytest.raises(ValidationError) as invalid:
            PrincipalRequest.model_validate({"name": "a", "max_hourly_spend_usd": bad})
        assert invalid.value.errors()[0]["loc"] == ("max_hourly_spend_usd",)
    # What can be kept is kept: in free-form JSON that is any integer (it
    # is stored as JSON text), any finite float, and the word "nan".
    kept = TaskRequest.model_validate({"template": "t", "parameters": {
        "n": 2 ** 70, "m": -BIG, "x": 1.5e308, "flag": True, "s": "nan"}})
    assert kept.parameters["n"] == 2 ** 70
    assert CreateVolumeRequest.model_validate(
        {"name": "v", "zone": "z", "size_gb": SQLITE_MAX}).size_gb == SQLITE_MAX


# Integers in the URL that a handler clamps instead of refusing, each
# pinned by its own test: an event cursor past every id reads as "nothing
# new" (round 4), the session list clamps its page size to 1..1000, and
# turns_after is only compared with step numbers, never stored.
CLAMPED_URL_INTEGERS = {("/harness/sessions", "limit"),
                        ("/harness/sessions/{session_id}", "turns_after"),
                        ("/harness/sessions/{session_id}/events", "after")}


def test_every_number_in_a_url_is_refused_when_it_cannot_be_kept(owner):
    loose = []
    for route in api_routes(owner.app):
        dependant = flat(route)
        for param in [*dependant.query_params, *dependant.path_params,
                      *dependant.header_params, *dependant.cookie_params]:
            kinds = str(param.field_info.annotation)
            if "float" in kinds:
                poisons = ["nan", "inf", "-inf", "1e400", "NaN", "Infinity"]
            elif "int" in kinds:
                if (route.path, param.alias) in CLAMPED_URL_INTEGERS:
                    continue
                poisons = [str(BIG), str(-BIG - 1), "9" * 5000]
            else:
                continue
            for poison in poisons:
                _value, errors = param.validate(poison, {}, loc=("query", param.alias))
                if not errors:
                    loose.append((route.path, param.alias, poison))
    assert loose == []


def test_the_clamped_url_integers_answer_without_a_500(owner):
    sid = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]
    for value in (str(BIG), str(-BIG - 1), str(10 ** 30)):
        assert owner.get("/harness/sessions", params={"limit": value}).status_code == 200
        assert owner.get(f"/harness/sessions/{sid}",
                         params={"turns_after": value}).status_code == 200
        assert owner.get(f"/harness/sessions/{sid}/events", params={
            "after": value, "stream": "false", "wait_seconds": 0}).status_code == 200


def test_no_route_answers_with_a_json_writer_that_can_fail(owner):
    from fastapi.responses import JSONResponse

    from app.main import SafeJSONResponse

    plain = [route.path for route in api_routes(owner.app)
             if issubclass(route.response_class, JSONResponse)
             and not issubclass(route.response_class, SafeJSONResponse)]
    assert plain == []


# == the sweep: every route, every poison ===================================================
# For every route of the real app: numbers and text the database or strict
# JSON cannot hold, in the URL, in every field of the body (and one level
# inside its dicts and lists), and as the whole body under four content
# types. Three things must hold for every request:
#   1. it is not answered with a 500 (502, 503 and 504 are the app's own
#      written answers for a cloud or a model that cannot be reached),
#   2. a JSON answer is strict JSON (no NaN or Infinity token),
#   3. when it is refused (4xx), nothing was stored.
#
# Not swept, and why: the three WebSocket routes (not HTTP answers; their
# message handling is covered by the handler's except), the dashboard
# mount and FastAPI's documentation pages. No route is skipped for needing
# a live instance: one mock instance is launched first and its id is used
# wherever a path names an instance.

BAD_NUMBERS = ["NaN", "Infinity", "-Infinity", "1e400", "-1e400",
               str(BIG), str(-BIG - 1), "1" + "0" * 5000]
LONE_SURROGATE = '"x\\ud83d"'
BAD_URL_NUMBERS = ["nan", "inf", "-inf", "1e400", str(BIG), str(-BIG - 1), "9" * 5000]
WHOLE_BODIES = [b"\xff\xfe", b"NaN", b"[1e400]", b'{"a": NaN}', b'{"a": {"b": [Infinity]}}',
                ('{"a": %d}' % BIG).encode(), b'{"a": 1' + b"0" * 5000 + b"}",
                b'"x\\ud83d"', b'{"x\\ud83d": 1}', b'{"a": "x\\ud83d"}']
CONTENT_TYPES = ["application/json", "text/plain", None, "application/octet-stream"]

# Rows that only record what happened (a refusal may be audited, a
# background loop may log or sample). Everything else is state: a new id
# there after a 4xx is a side effect.
LOG_TABLES = {"audit_log", "task_logs", "task_events", "notifications",
              "telemetry_samples", "proxy_requests", "harness_events",
              "run_capsule_results", "run_capsule_result_summaries", "agent_steps",
              "machine_types"}
# Tables whose rows are rewritten in place: their whole content is state.
IN_PLACE_TABLES = {"preferences", "project_brief", "instance_names",
                   "harness_tier_policies"}

AUTOWAKE = {"name": "manifold/coder", "model_id": "Qwen/Qwen3-8B", "provider": "lambda",
            "instance_type": "gpu_1x_a10", "region": "us-west-1",
            "max_active_seconds": 14400, "idle_timeout_seconds": 900,
            "max_lifetime_seconds": 28800}
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16, "temperature": 0.5, "seed": 7}

# A body that would be valid, per route, so that a poisoned field is the
# only thing wrong with the request and the handler is really reached. A
# route without an entry is poisoned through its model's field names.
BASE_BODIES = {
    ("POST", "/instances"): {**A10, "name": "box", "purpose": "sweep", "bootstrap": "",
                             "extra_filesystems": [], "idle_timeout_seconds": 1800,
                             "max_lifetime_seconds": 7200, "max_active_seconds": 7200},
    ("POST", "/instances/{instance_id}/idle-timeout"): {"idle_timeout_seconds": 1800},
    ("POST", "/instances/{instance_id}/max-lifetime"): {"max_lifetime_seconds": 7200},
    ("POST", "/instances/{instance_id}/max-active"): {"max_active_seconds": 7200},
    ("POST", "/instances/{instance_id}/keep-alive"): {"enabled": True},
    ("POST", "/instances/{instance_id}/name"): {"name": "box"},
    ("POST", "/instances/{instance_id}/run"): {"command": "true", "timeout": 5},
    ("POST", "/instances/{instance_id}/run-detached"): {"command": "true", "note": "n"},
    ("POST", "/instances/{instance_id}/endpoints"): {"port": 8001, "model_id": "m", "note": ""},
    ("POST", "/instances/{instance_id}/chat"): {
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
        "temperature": 0.5, "port": 8000},
    ("POST", "/instances/{instance_id}/loras/load"): {
        "lora_name": "a", "lora_path": "/data/outputs/a", "port": 8000},
    ("POST", "/instances/{instance_id}/loras/unload"): {"lora_name": "a", "port": 8000},
    ("POST", "/tasks"): {
        "template": "sglang-serve", "auto_manage": False, "depends_on": [],
        "code_revision": "abc", "input_artifacts": [{"path": "x", "sha256": "a" * 64}],
        "parameters": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "port": 8000,
                       "mem_fraction_static": 0.5, "enable_lora": False}},
    ("POST", "/templates/{name}/render"): {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "port": 8000, "mem_fraction_static": 0.5},
    ("POST", "/templates/{name}/copy"): {
        "parameters": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "port": 8000},
        "with_token": False},
    ("PUT", "/preferences"): {
        "guardrails": {"max_hourly_spend_usd": 5.0, "max_concurrent_instances": 2,
                       "monthly_budget_usd": 100.0},
        "data_safety": {"max_local_gib": 5.0, "scope": "all"},
        "approvals": {"launch_gpu": True}, "notifications": {"instance_idle": True},
        "templates": {"favorites": ["vllm-serve"]}, "worklog": {"mirror_dir": ""},
        "onboarding": {"completed": True}},
    ("POST", "/principals"): {"name": "sweep-bot", "role": "viewer",
                              "max_hourly_spend_usd": 2.5},
    ("POST", "/harness/sessions"): {
        "model": "scripted", "title": "t", "temperature": 0.2, "token_budget": 1000,
        "spend_limit_usd": 1.0, "max_output_tokens": 256, "context_window": 8192,
        "gated_classes": [], "mcp_servers": [], "note": "n"},
    ("POST", "/harness/sessions/{session_id}/messages"): {"content": "hi"},
    ("POST", "/harness/sessions/{session_id}/interrupt"): {"cancel": False},
    ("POST", "/harness/sessions/{session_id}/resume"): {"token_budget": 1000,
                                                        "spend_limit_usd": 1.0},
    ("POST", "/harness/sessions/{session_id}/fork"): {"from_step": 0, "title": "t"},
    ("POST", "/harness/sessions/{session_id}/rollback"): {"checkpoint_id": "cp_x"},
    ("POST", "/harness/sessions/{session_id}/subagents"): {
        "role": "explorer", "goal": "find tests", "max_steps": 5, "token_budget": 1000,
        "spend_limit_usd": 1.0},
    ("POST", "/harness/subagents/{subagent_id}/message"): {"message": "keep going"},
    ("POST", "/harness/subagents/{subagent_id}/wait"): {"timeout_seconds": 1.0},
    ("POST", "/harness/subagents/{subagent_id}/integrate"): {"strategy": "apply_check"},
    ("POST", "/harness/subagents/{subagent_id}/cancel"): {"cleanup_worktree": True},
    ("PUT", "/harness/sessions/{session_id}/limits"): {
        "token_budget": 100000, "spend_limit_usd": 2.5},
    ("PUT", "/harness/sessions/{session_id}/model"): {
        "model": "other-model", "context_window": 32000, "tool_mode": "auto"},
    ("PUT", "/harness/sessions/{session_id}/tier-policy"): {
        "deep_model": "cloud-70b", "auto_escalate_after_failures": 2,
        "max_escalations": 5, "require_approval": False},
    ("POST", "/harness/sessions/{session_id}/seal-capsule"): {
        "verification_command": "pytest -q", "verification_passed": True},
    ("POST", "/harness/evals"): {
        "name": "sweep",
        "workspace_root": "/tmp/nope",
        "tasks": [{"goal": "fix bug", "verification_command": "true"}],
        "candidates": [
            {"label": "a", "model_ref": "m1"},
            {"label": "b", "model_ref": "m2"},
        ],
        "max_steps_per_task": 4,
        "budget_usd_cap": 1.0},
    ("POST", "/agent-capsules/export-dataset"): {
        "capsule_ids": ["ac_000000000000"],
        "format": "sharegpt_tools",
        "dataset_name": "sweep.jsonl",
        "destination": "local"},
    ("POST", "/local-runners/start"): {
        "engine": "llamacpp", "model": "org/repo:Q4_K_M", "ctx_size": 32768,
        "n_gpu_layers": 999, "parallel": 2},
    ("POST", "/models/pull"): {"instance_id": "i-x", "name": "student.gguf"},
    ("POST", "/models/pulls/{pull_id}/cancel"): {"discard_partial": False},
    ("POST", "/models/install"): {"name": "student.gguf", "num_ctx": 32768},
    ("POST", "/models/plan"): {"model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                               "target_context": 4096, "max_num_seqs": 4},
    ("POST", "/models/deploy"): {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "purpose": "sweep", "plan": {"k": 1},
        "target_context": 4096, "max_num_seqs": 4, "auto_launch": True, **A10,
        "max_active_seconds": 7200, "max_lifetime_seconds": 7200,
        "idle_timeout_seconds": 1800},
    ("POST", "/clusters/launch"): {**A10, "node_count": 1, "name": "c"},
    ("POST", "/clusters/{cluster_id}/serve"): {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "purpose": "serve"},
    ("POST", "/clusters/{cluster_id}/jobs"): {
        "template": "ray-cluster", "parameters": {}, "purpose": "ray"},
    ("POST", "/volumes"): {"name": "vol-a", "zone": "us-central1-a", "size_gb": 100},
    ("POST", "/watches"): {"instance_type": "gpu_1x_a10", "region": "us-east-1"},
    ("POST", "/autopilot/runs"): {"goal": "list the instances", "brain": "local:x/y",
                                  "max_steps": 3, "approve_actions": []},
    ("POST", "/approvals/{approval_id}"): {"approve": False},
    ("POST", "/autopilot/approvals/{approval_id}"): {"approve": False},
    ("POST", "/audit/agent"): {"tool": "t", "args": {"a": 1}, "note": "", "result": ""},
    ("POST", "/agent/handshake"): {"session_id": "s"},
    ("POST", "/agent/context/{session_id}/update"): {"workspace_environment": {"a": 1},
                                                     "task_graphs": {"g": [1]}},
    ("POST", "/notifications/read"): {"ids": []},
    ("PUT", "/project-brief"): {"content": "x"},
    ("PUT", "/gateway/aliases"): {"aliases": {"fast": {"targets": ["instance:x"]}}},
    ("PATCH", "/gateway/aliases"): {"aliases": {"fast": {"targets": ["instance:x"]}}},
    ("POST", "/gateway/autowake-aliases"): AUTOWAKE,
    ("POST", "/v1/chat/completions"): CHAT,
    ("POST", "/v1/messages"): CHAT,
    ("POST", "/v1/messages/count_tokens"): CHAT,
    ("POST", "/v1/responses"): {"model": "m", "input": "hi", "max_output_tokens": 16,
                                "temperature": 0.5},
    ("POST", "/v1/embeddings"): {"model": "m", "input": ["x"], "dimensions": 8},
}


def state_digest(db_path: str) -> dict:
    """What the database holds as STATE: the ids in every table that is
    not a log, and the whole content of the tables rewritten in place."""
    con = sqlite3.connect(db_path)
    try:
        tables = [name for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        digest = {}
        for table in sorted(set(tables) - LOG_TABLES):
            columns = "*" if table in IN_PLACE_TABLES else "rowid"
            digest[table] = con.execute(
                f"SELECT {columns} FROM {table} ORDER BY rowid").fetchall()
        return digest
    finally:
        con.close()


def settle(db_path: str) -> dict:
    """After a request that was accepted, wait until the background work it
    started (a mock launch coming up, a job being dispatched) stops adding
    rows, so the next refusal is not blamed for them."""
    last = state_digest(db_path)
    quiet_since = time.monotonic()
    deadline = quiet_since + 5
    while time.monotonic() < deadline and time.monotonic() - quiet_since < 0.25:
        time.sleep(0.05)
        now = state_digest(db_path)
        if now != last:
            last, quiet_since = now, time.monotonic()
    return last


def poisoned_bodies(base: dict, fields: list[str]):
    """(description, JSON text) for every field of `base` and every name in
    `fields`, set to each bad value; and one level inside dicts and lists."""
    marker = "@@POISON@@"
    tokens = BAD_NUMBERS + [LONE_SURROGATE]

    def texts(body, where):
        text = json.dumps(body)
        assert text.count(json.dumps(marker)) == 1, where
        for token in tokens:
            yield f"{where} = {token[:24]}", text.replace(json.dumps(marker), token)

    for key in dict.fromkeys([*base, *fields]):
        yield from texts({**base, key: marker}, key)
        yield from texts({**base, key: {"k": marker}}, f"{key}.k")
        yield from texts({**base, key: [marker]}, f"{key}[0]")
        value = base.get(key)
        if isinstance(value, dict):
            for inner in value:
                yield from texts({**base, key: {**value, inner: marker}}, f"{key}.{inner}")
        if isinstance(value, list) and value and isinstance(value[0], dict):
            for inner in value[0]:
                yield from texts({**base, key: [{**value[0], inner: marker}]},
                                 f"{key}[0].{inner}")


def model_field_names(route) -> list[str]:
    names: list[str] = []
    for param in flat(route).body_params:
        annotation = param.field_info.annotation
        for choice in getattr(annotation, "__args__", (annotation,)):
            names.extend(getattr(choice, "model_fields", {}))
    return names


@pytest.fixture
def no_network(monkeypatch):
    """Nothing in the sweep may leave this machine: a connect to anything
    but a local socket path fails at once."""
    import socket

    real_connect = socket.socket.connect

    def connect(self, address):
        if isinstance(address, (str, bytes)):
            return real_connect(self, address)
        raise OSError(f"the sweep blocks the network: {address!r}")

    def no_dns(*args, **kwargs):
        raise socket.gaierror("the sweep blocks DNS")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)


def test_route_sweep_no_poison_answers_500_or_is_stored_on_a_refusal(owner, no_network):
    app = owner.app
    db_path = db_file(owner)

    # Real ids for the paths: one mock instance, one session, one task.
    launch_id, instance_id = launch_active(owner)
    session_id = owner.post("/harness/sessions", json={"model": "scripted"}).json()["id"]
    task_id = owner.post("/tasks", json=SGLANG).json()["task"]["id"]
    path_values = {"instance_id": instance_id, "session_id": session_id, "task_id": task_id,
                   "launch_id": launch_id, "name": "sglang-serve", "port": "8001"}

    # The two task streams follow a task until it settles, its log waits for
    # that up to `wait_seconds`, and the task above is a model server that
    # never does. What the sweep opens (a number that IS accepted) must end,
    # so those paths get a task that was cancelled while queued.
    settled_id = owner.post("/tasks", json=SGLANG).json()["task"]["id"]
    assert owner.post(f"/tasks/{settled_id}/cancel").status_code == 200
    assert owner.get(f"/tasks/{settled_id}").json()["status"] == "failed"

    def url_of(route) -> str:
        url = route.path
        values = path_values
        if route.path.endswith("/stream") or any(
                p.alias == "wait_seconds" for p in flat(route).query_params):
            values = {**path_values, "task_id": settled_id}
        for name in route.param_convertors:
            url = url.replace("{%s}" % name, values.get(name, "x"))
            url = url.replace("{%s:path}" % name, values.get(name, "x"))
        return url

    def shared_views() -> dict[str, int]:
        """The status of every GET that takes no stream, as one reader
        would see it now."""
        statuses = {}
        for route in api_routes(app):
            if "GET" in route.methods and not route.path.endswith("/stream"):
                params = {"stream": "false", "wait_seconds": "0"} if route.path.endswith(
                    "/events") else {}
                resp = owner.get(url_of(route), params=params)
                statuses[route.path] = resp.status_code
                if resp.headers.get("content-type", "").startswith("application/json"):
                    strict_json(resp.content)
        return statuses

    # One view does not answer 2xx in this app before any poison is sent:
    # /gcp/quota says 503 "not configured".
    views_before = shared_views()
    assert [path for path, status in views_before.items() if status >= 500] == ["/gcp/quota"]

    failures: list[str] = []
    sent = 0
    before = settle(db_path)

    def send(method: str, url: str, what: str, **kwargs) -> None:
        nonlocal before, sent
        sent += 1
        resp = owner.request(method, url, **kwargs)
        label = f"{method} {url[:80]} [{what}] -> {resp.status_code}"
        is_json = resp.headers.get("content-type", "").startswith("application/json")
        # 500 is a crash. 502, 503 and 504 are answers this app gives on
        # purpose (a cloud that cannot be reached with the network
        # blocked, a model that is still loading): fine when they are
        # written refusals, which is checked as JSON just below.
        if resp.status_code == 500 or (resp.status_code > 500 and not is_json):
            failures.append(label + " " + resp.text[:80])
        if is_json:
            try:
                strict_json(resp.content)
            except ValueError as exc:
                failures.append(f"{label}: the answer is not strict JSON ({exc})")
        if 400 <= resp.status_code < 500:
            after = state_digest(db_path)
            if after != before:
                changed = sorted(t for t in after if after[t] != before.get(t))
                failures.append(f"{label}: refused, but stored in {changed}")
                before = settle(db_path)
        elif method != "GET":
            before = settle(db_path)

    for route in api_routes(app):
        url = url_of(route)
        dependant = flat(route)
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            # -- numbers in the URL ----------------------------------------
            for param in dependant.query_params:
                kinds = str(param.field_info.annotation)
                if "int" not in kinds and "float" not in kinds:
                    continue
                # An accepted (clamped) cursor must not open a stream.
                quiet = {"stream": "false", "wait_seconds": "0", "max_seconds": "0",
                         "poll_interval": "0.01", "timeout": "1"}
                for poison in BAD_URL_NUMBERS:
                    params = {k: v for k, v in quiet.items()
                              if any(p.alias == k for p in dependant.query_params)}
                    send(method, url, f"?{param.alias}={poison[:24]}",
                         params={**params, param.alias: poison})
            for param in dependant.path_params:
                kinds = str(param.field_info.annotation)
                if "int" in kinds or "float" in kinds:
                    for poison in BAD_URL_NUMBERS:
                        send(method, route.path.replace("{instance_id}", instance_id)
                             .replace("{%s}" % param.alias, poison), f"path {param.alias}")

            # -- the body ---------------------------------------------------
            reads_a_body = bool(dependant.body_params) or (
                dependant.request_param_name is not None and method in ("POST", "PUT", "PATCH"))
            if not reads_a_body:
                continue
            for body in WHOLE_BODIES:
                for content_type in CONTENT_TYPES:
                    send(method, url, f"body {body[:24]!r} as {content_type}", content=body,
                         headers={"Content-Type": content_type} if content_type else {})
            base = BASE_BODIES.get((method, route.path), {})
            for where, text in poisoned_bodies(base, model_field_names(route)):
                send(method, url, where, content=text.encode("ascii"), headers=JSON)

    # Every shared view answers the next reader as it did before the sweep.
    views_after = shared_views()
    for path, status in views_after.items():
        if status >= 500 and status != views_before[path]:
            failures.append(f"afterwards GET {path} -> {status} (was {views_before[path]})")

    assert sent > 5000, sent              # the sweep really ran
    assert failures == [], f"{len(failures)} of {sent} requests:\n" + "\n".join(failures[:60])
