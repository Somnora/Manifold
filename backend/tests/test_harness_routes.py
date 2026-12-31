"""Phase 119: the agent harness's HTTP routes, roles and MCP bridge tools.

Everything here goes through the REAL app (create_app with the conftest
mocks): the role table, the token middleware, the lifespan's restart
recovery and shutdown order, the approvals routes. Only the model is
scripted (tests/harness_support.build_harness_app puts a FakeGateway over a
ScriptedModel behind the harness).

Covered: the PHASE_119_ROUTES role pins; a viewer refused every operator and
admin route; an operator refused a local session and the MCP server list,
and given 404 for an admin's local session (GET, events, SSE); local-session
approvals hidden from and undecidable by operators (both decide routes),
and an MCP card for a server not open to operators admin-only; an operator
controlling their own session and refused another's; local sessions refused
in open mode and in mock mode; the SSE format, headers, keep-alive and
404-before-stream; the JSON long-poll; a restart through two real apps on
one database (graceful, and a crash recovered at startup); and the MCP
bridge's harness tools going through `_call` with audit rows (actor mcp).

Requests that must share the harness's event loop go through ONE entered
TestClient (`As` swaps only the Authorization header): a TestClient that is
not entered runs each request on a fresh loop, and a run task started there
would die with it.
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.mcp_server as mcp_server
from app.auth import RESERVED_PRINCIPALS, ROUTE_ROLES
from app.db import Database
from app.harness.persistence import TEXT_NOT_STARTED
from app.harness.prompts import INTERRUPTED_CONTINUE_NOTE
from tests.harness_support import Reply, ScriptedModel, build_harness_app, call, isolate_home

OWNER = "owner-token-for-tests"

PHASE_119_ROUTES = {
    ("GET", "/harness/sessions"): "viewer",
    ("GET", "/harness/sessions/{session_id}"): "viewer",
    ("GET", "/harness/sessions/{session_id}/events"): "viewer",
    ("POST", "/harness/sessions"): "operator",
    ("POST", "/harness/sessions/{session_id}/messages"): "operator",
    ("POST", "/harness/sessions/{session_id}/interrupt"): "operator",
    ("POST", "/harness/sessions/{session_id}/resume"): "operator",
    ("POST", "/harness/sessions/{session_id}/fork"): "operator",
    ("POST", "/harness/sessions/{session_id}/rollback"): "operator",
    ("GET", "/harness/mcp-servers"): "admin",
}

PHASE_120_ROUTES = {
    ("GET", "/harness/sessions/{session_id}/swarm"): "viewer",
    ("POST", "/harness/subagents/{subagent_id}/wait"): "viewer",
    ("POST", "/harness/sessions/{session_id}/subagents"): "operator",
    ("POST", "/harness/subagents/{subagent_id}/message"): "operator",
    ("POST", "/harness/subagents/{subagent_id}/integrate"): "operator",
    ("POST", "/harness/subagents/{subagent_id}/cancel"): "operator",
}

PHASE_121_ROUTES = {
    ("GET", "/harness/sessions/{session_id}/tier-policy"): "viewer",
    ("PUT", "/harness/sessions/{session_id}/tier-policy"): "operator",
}

PHASE_123_ROUTES = {
    ("POST", "/harness/sessions/{session_id}/seal-capsule"): "operator",
    ("GET", "/harness/evals"): "viewer",
    ("POST", "/harness/evals"): "operator",
    ("GET", "/harness/evals/{eval_id}"): "viewer",
    ("POST", "/harness/evals/{eval_id}/cancel"): "operator",
}

PHASE_451_ROUTES = {
    ("PUT", "/harness/sessions/{session_id}/limits"): "operator",
}

PHASE_584_ROUTES = {
    ("PUT", "/harness/sessions/{session_id}/model"): "operator",
}

PHASE_126_ROUTES = {
    ("DELETE", "/harness/sessions/{session_id}/command-allows/{allow_id}"): "operator",
}

PHASE_127_ROUTES = {
    ("GET", "/harness/local-folders"): "admin",
    ("POST", "/harness/local-folders"): "admin",
    ("DELETE", "/harness/local-folders/{folder_id}"): "admin",
    ("GET", "/harness/sandbox"): "admin",
}

ALL_HARNESS_ROUTES = {
    **PHASE_119_ROUTES,
    **PHASE_120_ROUTES,
    **PHASE_121_ROUTES,
    **PHASE_123_ROUTES,
    **PHASE_126_ROUTES,
    **PHASE_451_ROUTES,
    **PHASE_584_ROUTES,
    **PHASE_127_ROUTES,
}

HARNESS_MCP_TOOLS = {
    "harness_start_session", "harness_list_sessions", "harness_get_session",
    "harness_send_message", "harness_wait_events", "harness_interrupt",
    "harness_resume", "harness_set_model", "harness_fork", "harness_rollback",
    "harness_list_mcp_servers",
}


# -- helpers ----------------------------------------------------------------------------


class As:
    """Requests through one entered TestClient under another token."""

    def __init__(self, client: TestClient, token: str):
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"}

    def get(self, url: str, **kwargs):
        return self.client.get(url, headers=self.headers, **kwargs)

    def post(self, url: str, json=None, **kwargs):
        return self.client.post(url, json=json, headers=self.headers, **kwargs)

    def put(self, url: str, json=None, **kwargs):
        return self.client.put(url, json=json, headers=self.headers, **kwargs)

    def call(self, method: str, url: str, json=None, **kwargs):
        if method == "GET":
            return self.get(url, **kwargs)
        return self.client.request(method, url, json=json, headers=self.headers, **kwargs)


def mint(owner: TestClient, name: str, role: str) -> As:
    resp = owner.post("/principals", json={"name": name, "role": role})
    assert resp.status_code == 201, resp.text
    return As(owner, resp.json()["token"])


def wait_for(predicate, timeout: float = 15.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s")
        time.sleep(interval)


def settled(client, sid: str, statuses=("completed",), timeout: float = 15.0) -> dict:
    """Wait until the session is in one of `statuses` with no live run."""
    def check():
        view = client.get(f"/harness/sessions/{sid}").json()
        return view if view["status"] in statuses and not view["running"] else None
    return wait_for(check, timeout=timeout)


def concrete(path: str) -> str:
    return (
        path.replace("{session_id}", "hs_000000000000")
            .replace("{subagent_id}", "hs_000000000000")
            .replace("{eval_id}", "ev_000000000000")
            .replace("{allow_id}", "allow_000000000000")
            .replace("{folder_id}", "folder_000000000000")
    )


def sse_blocks(text: str) -> list[str]:
    return [block for block in text.split("\n\n") if block]


def sse_data_events(text: str) -> list[tuple[int, dict]]:
    """(id, event) per data block; asserts each block's shape."""
    out = []
    for block in sse_blocks(text):
        if block.startswith(":"):
            continue
        id_line, data_line = block.split("\n")
        assert id_line.startswith("id: ") and data_line.startswith("data: "), block
        out.append((int(id_line[len("id: "):]), json.loads(data_line[len("data: "):])))
    return out


@pytest.fixture
def model():
    return ScriptedModel()


@pytest.fixture
def owner(tmp_path, monkeypatch, model):
    """The admin (the .env token) on an app with auth on."""
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"}) as client:
        yield client


@pytest.fixture
def open_client(tmp_path, monkeypatch, model):
    """No token configured: every caller is "api" with the admin role."""
    isolate_home(monkeypatch, tmp_path)
    with TestClient(build_harness_app(tmp_path, model)) as client:
        yield client


def local_folder(tmp_path, name: str = "proj"):
    folder = tmp_path / "work" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# == the role table ======================================================================


def test_phase_119_routes_are_pinned_and_are_the_apps_harness_routes(owner):
    for route, role in ALL_HARNESS_ROUTES.items():
        assert ROUTE_ROLES.get(route) == role, route
    assert {k for k in ROUTE_ROLES if k[1].startswith("/harness")} == set(ALL_HARNESS_ROUTES)
    served = {(method, route.path) for route in owner.app.routes
              if getattr(route, "path", "").startswith("/harness")
              for method in (route.methods or ()) if method != "HEAD"}
    assert served == set(ALL_HARNESS_ROUTES)


def test_harness_is_a_reserved_principal_name(owner):
    assert "harness" in RESERVED_PRINCIPALS
    assert owner.post("/principals", json={"name": "harness"}).status_code == 422


def test_a_viewer_is_refused_every_operator_and_admin_route(owner):
    viewer = mint(owner, "watcher", "viewer")
    for (method, path), role in ALL_HARNESS_ROUTES.items():
        url = concrete(path)
        if role == "viewer":
            resp = viewer.call(method, url, json={})
            assert resp.status_code in (200, 404), (method, path, resp.text)
            continue
        resp = viewer.call(method, url, json={})
        assert resp.status_code == 403, (method, path, resp.text)
        detail = resp.json()["detail"]
        assert "watcher" in detail and "viewer" in detail and role in detail, detail


def test_an_operator_cannot_open_a_local_session_or_read_the_mcp_server_list(
        owner, tmp_path):
    operator = mint(owner, "worker", "operator")
    resp = operator.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local",
        "workspace_root": str(local_folder(tmp_path))})
    assert resp.status_code == 403
    assert "admin" in resp.json()["detail"]
    assert operator.get("/harness/mcp-servers").status_code == 403
    assert owner.get("/harness/mcp-servers").status_code == 200


def test_a_misspelled_option_is_a_422_not_a_silently_weaker_session(owner):
    resp = owner.post("/harness/sessions", json={"model": "m", "gated_class": ["file_write"]})
    assert resp.status_code == 422


# == local sessions: admin only ===========================================================


def test_an_admins_local_session_is_invisible_to_operators_and_viewers(owner, tmp_path):
    created = owner.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local",
        "workspace_root": str(local_folder(tmp_path))})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    assert created.json()["sandbox"] == "host"
    operator = mint(owner, "worker", "operator")
    viewer = mint(owner, "watcher", "viewer")
    for caller in (operator, viewer):
        assert caller.get(f"/harness/sessions/{sid}").status_code == 404
        assert caller.get(f"/harness/sessions/{sid}/events",
                          params={"stream": "false"}).status_code == 404
        sse = caller.get(f"/harness/sessions/{sid}/events",
                         params={"stream": "true", "max_seconds": 5})
        assert sse.status_code == 404
        assert sse.headers["content-type"].startswith("application/json")
        listed = caller.get("/harness/sessions").json()["sessions"]
        assert sid not in [s["id"] for s in listed]
    # A control route answers 403 (the design's rule), never runs anything.
    refused = operator.post(f"/harness/sessions/{sid}/messages", json={"content": "hi"})
    assert refused.status_code == 403
    assert "admin" in refused.json()["detail"]
    # The admin sees all of it.
    assert owner.get(f"/harness/sessions/{sid}").status_code == 200
    assert sid in [s["id"] for s in owner.get("/harness/sessions").json()["sessions"]]


def test_a_local_sessions_approval_is_hidden_from_and_refused_to_operators(
        owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(Reply(tool_calls=[call("run_shell", {"command": "touch made.txt"})]),
               Reply(content="Created it."))
    created = owner.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local", "workspace_root": str(folder),
        "message": "make a file"})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]

    def card():
        cards = [a for a in owner.get("/approvals/pending").json()["approvals"]
                 if a["run_id"] == f"harness:{sid}"]
        return cards[0] if cards else None
    pending = wait_for(card)
    assert pending["action"] == "shell_mutating"
    assert pending["run_goal"] == "make a file"
    assert pending["args"]["expires_at"]

    operator = mint(owner, "worker", "operator")
    listed = operator.get("/approvals/pending").json()["approvals"]
    assert pending["id"] not in [a["id"] for a in listed]
    for path in (f"/approvals/{pending['id']}", f"/autopilot/approvals/{pending['id']}"):
        refused = operator.post(path, json={"approve": True})
        assert refused.status_code == 403, path
        assert "needs admin" in refused.json()["detail"]
    assert not (folder / "made.txt").exists()

    decided = owner.post(f"/approvals/{pending['id']}", json={"approve": True})
    assert decided.status_code == 200
    view = settled(owner, sid)
    assert (folder / "made.txt").exists()
    tool_turn = [t for t in view["turns"] if t["role"] == "tool"][0]
    assert tool_turn["meta"]["approval"] == "approved"
    audit = owner.get("/audit", params={"limit": 200}).json()["entries"]
    actors = {(e["action"], e["actor"]) for e in audit}
    assert ("approval_approved", "owner") in actors
    assert ("harness_session_start", "owner") in actors
    # Tool rows are the harness's, and a local session's carry no command.
    shell = [json.loads(e["detail"]) for e in audit
             if e["action"] == "harness_shell" and e["actor"] == "harness"]
    assert shell and all("command" not in row for row in shell)


def test_an_mcp_card_needs_admin_unless_its_server_is_open_to_operators(owner, tmp_path):
    (tmp_path / "data" / "mcp_servers.json").write_text(json.dumps({"mcpServers": {
        "closed": {"command": "closed-server"},
        "open": {"command": "open-server", "operators": True}}}))
    operator = mint(owner, "worker", "operator")
    created = operator.post("/harness/sessions", json={"model": "m"})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    db = owner.app.state.orchestrator.db

    def mcp_card(server: str) -> str:
        return db.create_approval(f"harness:{sid}", 1, "external_mcp_write", {
            "tool": f"mcp__{server}__write", "call_id": "c1", "server": server,
            "preview": {"server": server, "tool": "write", "arguments": {}}})
    closed, opened = mcp_card("closed"), mcp_card("open")
    spend = db.create_approval(f"harness:{sid}", 1, "gpu_spend",
                               {"tool": "manifold_ops", "call_id": "c2", "preview": {}})
    # A non-local session's cards are visible to the operator...
    listed = {a["id"] for a in operator.get("/approvals/pending").json()["approvals"]}
    assert {closed, opened, spend} <= listed
    # ...but only the admin may send a call to a server not open to operators.
    assert operator.post(f"/approvals/{closed}", json={"approve": True}).status_code == 403
    assert operator.post(f"/approvals/{opened}", json={"approve": False}).status_code == 200
    assert operator.post(f"/approvals/{spend}", json={"approve": False}).status_code == 200
    assert owner.post(f"/approvals/{closed}", json={"approve": False}).status_code == 200
    # Naming the admin-only server at creation is refused for the operator.
    refused = operator.post("/harness/sessions", json={"model": "m", "mcp_servers": ["closed"]})
    assert refused.status_code == 403


def test_local_sessions_are_refused_in_open_mode(open_client, tmp_path):
    resp = open_client.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local",
        "workspace_root": str(local_folder(tmp_path))})
    assert resp.status_code == 409
    assert "API token" in resp.json()["detail"]


def test_local_sessions_are_refused_in_mock_mode(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, api_token=OWNER, mock=True)
    with TestClient(application) as client:
        resp = client.post("/harness/sessions", json={
            "model": "m", "workspace_kind": "local",
            "workspace_root": str(local_folder(tmp_path))})
    assert resp.status_code == 409
    assert "mock mode" in resp.json()["detail"]


# == control: the creator or an admin ======================================================


def test_an_operator_controls_their_own_session_and_not_anothers(owner, model):
    model.push(Reply(content="Hello."), Reply(content="Hello again."))
    worker = mint(owner, "worker", "operator")
    other = mint(owner, "worker-two", "operator")
    viewer = mint(owner, "watcher", "viewer")
    created = worker.post("/harness/sessions", json={"model": "m", "message": "hi"})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    assert created.json()["created_by"] == "worker"
    settled(owner, sid)

    for path, body in ((f"/harness/sessions/{sid}/messages", {"content": "x"}),
                       (f"/harness/sessions/{sid}/interrupt", {}),
                       (f"/harness/sessions/{sid}/resume", {}),
                       (f"/harness/sessions/{sid}/fork", {"from_step": 0}),
                       (f"/harness/sessions/{sid}/rollback", {"checkpoint_id": "ckpt_x"})):
        refused = other.post(path, json=body)
        assert refused.status_code == 403, path
        assert "belongs to worker" in refused.json()["detail"], path

    sent = worker.post(f"/harness/sessions/{sid}/messages", json={"content": "again"})
    assert sent.status_code == 202, sent.text
    assert sent.json()["started"] is True
    view = settled(owner, sid)
    assert [t["content"] for t in view["turns"] if t["role"] == "assistant"] == [
        "Hello.", "Hello again."]
    # A viewer reads a non-local session; the admin may control it.
    assert viewer.get(f"/harness/sessions/{sid}").status_code == 200
    forked = owner.post(f"/harness/sessions/{sid}/fork", json={"from_step": 1})
    assert forked.status_code == 201, forked.text
    assert forked.json()["session"]["parent_session_id"] == sid
    audit = {e["action"]: e["actor"]
             for e in owner.get("/audit", params={"limit": 200}).json()["entries"]}
    assert audit["harness_session_message"] == "worker"
    assert audit["harness_session_fork"] == "owner"


# == the event feed ========================================================================


def test_the_sse_stream_sends_id_and_data_lines_and_keep_alives(
        owner, model, monkeypatch):
    model.push(Reply(content="Streamed answer."))
    sid = owner.post("/harness/sessions", json={"model": "m", "message": "go"}).json()["id"]
    settled(owner, sid)

    resp = owner.get(f"/harness/sessions/{sid}/events",
                     params={"stream": "true", "max_seconds": 0.3})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"
    events = sse_data_events(resp.text)
    ids = [event_id for event_id, _ in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert all(event_id == event["id"] for event_id, event in events)
    kinds = [event["kind"] for _, event in events]
    assert "session_status" in kinds and "assistant_turn" in kinds
    reply = next(e for _, e in events if e["kind"] == "assistant_turn")
    assert reply["data"]["content"] == "Streamed answer."
    assert resp.text.rstrip().splitlines()[-1].startswith(": stream ended")

    # Nothing new after the last id: only keep-alive comments.
    monkeypatch.setattr(main_module, "HARNESS_SSE_KEEPALIVE_SECONDS", 0.05)
    quiet = owner.get(f"/harness/sessions/{sid}/events",
                      params={"stream": "true", "after": ids[-1], "max_seconds": 0.3})
    assert sse_data_events(quiet.text) == []
    assert ": keep-alive" in quiet.text
    # An EventSource reconnecting sends Last-Event-ID; it counts as the cursor.
    resumed = owner.get(f"/harness/sessions/{sid}/events",
                        params={"stream": "true", "max_seconds": 0.2},
                        headers={"Last-Event-ID": str(ids[-1])})
    assert sse_data_events(resumed.text) == []


def test_the_sse_stream_refuses_an_unknown_session_before_streaming(owner):
    resp = owner.get("/harness/sessions/hs_nothinghere/events",
                     params={"stream": "true", "max_seconds": 5})
    assert resp.status_code == 404
    assert resp.headers["content-type"].startswith("application/json")
    assert "not found" in resp.json()["detail"]


def test_the_json_long_poll_waits_only_while_the_session_is_busy(owner, model):
    model.push(Reply(hang=True))
    sid = owner.post("/harness/sessions", json={"model": "m", "message": "go"}).json()["id"]
    wait_for(lambda: model.hanging.is_set())

    first = owner.get(f"/harness/sessions/{sid}/events", params={"stream": "false"}).json()
    assert first["status"] == "running" and first["events"]
    assert first["next_after"] == first["events"][-1]["id"]
    assert "did" not in first               # what the run did is said when it rests

    started = time.monotonic()
    parked = owner.get(f"/harness/sessions/{sid}/events", params={
        "stream": "false", "after": first["next_after"], "wait_seconds": 0.4}).json()
    assert time.monotonic() - started >= 0.35
    assert parked["events"] == [] and parked["next_after"] == first["next_after"]
    assert parked["status"] == "running"

    stopped = owner.post(f"/harness/sessions/{sid}/interrupt", json={})
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "paused"
    after_stop = owner.get(f"/harness/sessions/{sid}/events", params={
        "stream": "false", "after": first["next_after"]}).json()
    assert ({"status": "paused", "reason": "interrupted_by_user"}
            in [e["data"] for e in after_stop["events"] if e["kind"] == "session_status"])
    assert (after_stop["status"], after_stop["status_reason"]) == ("paused",
                                                                  "interrupted_by_user")
    assert after_stop["did"] is None        # there is no folder in this session
    # At rest nothing is coming, so a long wait answers at once.
    started = time.monotonic()
    rest = owner.get(f"/harness/sessions/{sid}/events", params={
        "stream": "false", "after": after_stop["next_after"], "wait_seconds": 30}).json()
    assert time.monotonic() - started < 2.0
    assert rest["events"] == []


def test_a_quiet_long_poll_answers_once_the_run_stops(owner, model):
    """live=false: a client that pays for every answer gets the reply once,
    whole, and not in pieces first."""
    model.push(Reply(content="Hello. " * 200, wait_for=(go_on := asyncio.Event())))
    sid = owner.post("/harness/sessions", json={"model": "m", "message": "go"}).json()["id"]
    path = f"/harness/sessions/{sid}/events"
    early = owner.get(path, params={"stream": "false", "live": "false",
                                    "wait_seconds": 0.2}).json()
    assert early["status"] == "running" and early["more"] is False
    assert "assistant_turn" not in [e["kind"] for e in early["events"]]

    owner.portal.call(go_on.set)
    done = owner.get(path, params={"stream": "false", "live": "false", "wait_seconds": 20,
                                   "after": early["next_after"]}).json()
    assert done["status"] == "completed" and done["more"] is False
    assert [e["kind"] for e in done["events"]] == ["assistant_turn", "session_status"]
    # A stream shows text as it is written; asking it not to is a mistake.
    refused = owner.get(path, params={"live": "false"})
    assert refused.status_code == 422 and "always live" in refused.json()["detail"]


# == restart through the real app ===========================================================


def test_a_restart_pauses_the_session_and_the_next_backend_resumes_it(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model_a = ScriptedModel([Reply(content="Working on it", hang_after_content=True)])
    with TestClient(build_harness_app(tmp_path, model_a)) as app_a:
        sid = app_a.post("/harness/sessions",
                         json={"model": "m", "message": "start working"}).json()["id"]
        wait_for(lambda: model_a.hanging.is_set())
        assert app_a.get(f"/harness/sessions/{sid}").json()["status"] == "running"
    # App A's lifespan shutdown stopped the run on purpose.

    model_b = ScriptedModel([Reply(content="All done.")])
    with TestClient(build_harness_app(tmp_path, model_b)) as app_b:
        view = app_b.get(f"/harness/sessions/{sid}").json()
        assert (view["status"], view["status_reason"]) == ("paused", "interrupted_by_restart")
        partial = [t for t in view["turns"] if t["role"] == "assistant"][-1]
        assert partial["content"] == "Working on it" and partial["meta"]["interrupted"] is True

        resumed = app_b.post(f"/harness/sessions/{sid}/resume", json={})
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["from_status"] == "paused"
        view = settled(app_b, sid)
        assert view["turns"][-1]["content"] == "All done."
    messages = model_b.payloads[0]["messages"]
    assert {"role": "assistant", "content": "Working on it"} in [
        {k: m.get(k) for k in ("role", "content")} for m in messages]
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"].startswith(INTERRUPTED_CONTINUE_NOTE)


def test_startup_pauses_what_a_crashed_backend_left_running(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    with TestClient(build_harness_app(tmp_path)) as app_a:
        sid = app_a.post("/harness/sessions", json={"model": "m"}).json()["id"]

    # A crash: the row says running, a tool call has no result and its
    # approval card is still pending; no shutdown ever ran.
    db = Database(str(tmp_path / "data" / "test.db"))
    db.add_harness_turn(sid, "user", content="read the notes")
    owner_turn = db.add_harness_turn(sid, "assistant", content="", tool_calls=[
        {"id": "c1", "name": "read_file", "arguments": json.dumps({"path": "@scratch/x"})}])
    assert db.start_harness_run(sid, ("idle",)) is not None
    card = db.create_approval(f"harness:{sid}", owner_turn["step_index"], "file_write",
                              {"tool": "read_file", "call_id": "c1", "preview": {}})
    db.close()

    with TestClient(build_harness_app(tmp_path)) as app_b:
        view = app_b.get(f"/harness/sessions/{sid}").json()
        assert (view["status"], view["status_reason"]) == ("paused", "interrupted_by_restart")
        synthetic = view["turns"][-1]
        assert synthetic["role"] == "tool" and synthetic["tool_call_id"] == "c1"
        assert synthetic["content"] == TEXT_NOT_STARTED.format(cause="interrupted_by_restart")
        assert card not in [a["id"] for a in app_b.get("/approvals/pending").json()["approvals"]]
        audit = app_b.get("/audit", params={"limit": 50}).json()["entries"]
        recovered = [e for e in audit if e["action"] == "harness_sessions_recovered"]
        assert recovered and recovered[0]["actor"] == "backend"
        assert json.loads(recovered[0]["detail"])["sessions"] == [sid]
        assert app_b.app.state.orchestrator.db.get_approval(card)["status"] == "expired"


# == the MCP bridge =========================================================================


@pytest.fixture
async def bridge(tmp_path, monkeypatch):
    """The real app (open mode) with the MCP module's HTTP client pointed at
    it in-process, as tests/test_mcp.py's mcp_wired does. Yields the model."""
    from asgi_lifespan import LifespanManager
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel()
    application = build_harness_app(tmp_path, model)
    async with LifespanManager(application) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://manifold.test")
        try:
            yield model
        finally:
            await mcp_server._client.aclose()
            mcp_server._client = old


async def test_the_bridge_has_every_harness_tool_with_a_note_and_a_description():
    tools = {t.name: t for t in await mcp_server.mcp.list_tools()}
    assert HARNESS_MCP_TOOLS <= set(tools)
    for name in HARNESS_MCP_TOOLS:
        assert "note" in tools[name].inputSchema["properties"], name
        assert len(tools[name].description or "") > 80, name


async def test_the_bridge_drives_a_session_over_http_and_every_call_is_audited(bridge):
    model = bridge
    model.push(Reply(content="First answer."), Reply(content="Second answer."))

    started = await mcp_server.harness_start_session(
        model="m", message="hello", note="phase 119 bridge test")
    assert "error" not in started, started
    sid = started["id"]

    async def follow(after: int = 0) -> dict:
        for _ in range(200):
            got = await mcp_server.harness_wait_events(sid, after=after, wait_seconds=1)
            assert "error" not in got, got
            after = got["next_after"]
            if got["status"] not in ("running", "waiting_approval"):
                return got
        raise AssertionError("the session never settled")
    done = await follow()
    assert done["status"] == "completed"

    view = await mcp_server.harness_get_session(sid)
    assert view["turns"][-1]["content"] == "First answer."
    newer = await mcp_server.harness_get_session(sid, turns_after=view["turns"][-1]["step_index"])
    assert newer["turns"] == []
    listed = await mcp_server.harness_list_sessions(limit=5)
    assert sid in [s["id"] for s in listed["sessions"]]

    sent = await mcp_server.harness_send_message(sid, "and again")
    assert sent["started"] is True
    assert (await follow(done["next_after"]))["status"] == "completed"

    # Refusals come back as the backend's own sentence.
    not_running = await mcp_server.harness_interrupt(sid)
    assert "not running" in not_running["error"]
    nothing = await mcp_server.harness_resume(sid)
    assert "nothing to resume" in nothing["error"]
    changed = await mcp_server.harness_set_model(sid, "n")
    assert (changed["model_ref"], changed["previous_model_ref"]) == ("n", "m")
    missing = await mcp_server.harness_rollback(sid, "ckpt_missing")
    assert "error" in missing
    forked = await mcp_server.harness_fork(sid, from_step=1)
    assert forked["session"]["parent_session_id"] == sid
    servers = await mcp_server.harness_list_mcp_servers()
    assert servers["servers"] == [] and servers["config_error"] is None
    # The long-poll's wait is capped under the MCP client's request timeout.
    capped = await mcp_server.harness_wait_events(sid, after=10 ** 9, wait_seconds=500)
    assert capped["events"] == []
    await asyncio.sleep(0)

    resp = await mcp_server._http().get("/audit", params={"actor": "mcp", "limit": 200})
    rows = [(e["action"], json.loads(e["detail"])) for e in resp.json()["entries"]]
    assert HARNESS_MCP_TOOLS <= {action for action, _ in rows}
    by_tool = {action: detail for action, detail in rows}
    assert by_tool["harness_start_session"]["note"] == "phase 119 bridge test"
    assert by_tool["harness_start_session"]["args"]["message_chars"] == len("hello")
    assert "hello" not in json.dumps(by_tool["harness_start_session"]["args"])
    assert by_tool["harness_interrupt"]["result"].startswith("rejected:")
    waits = [d["args"]["wait_seconds"] for a, d in rows if a == "harness_wait_events"]
    assert max(waits) == mcp_server.CALL_SECONDS
