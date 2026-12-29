"""Phase 126: "Approve and allow for this session".

A person approving a shell card may add: do not ask again for this exact
command in this session. This file checks the three layers of that:

- the pure rule in approvals.py (which cards may offer it, what counts as
  the same command);
- the card itself (ApprovalGate marks it, and never when the shown command
  is not the exact command);
- the real app: the decide route grants it, the run then skips the card for
  the same command and only for that one, the session view lists it, the
  revoke route takes it back, only who controls the session may do either,
  a revoked key's allow stops counting, and no command reaches the audit
  log.

The route tests run real commands in a temp folder on the host sandbox,
like test_harness_routes.py, whose helpers they borrow.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.auth import ROUTE_ROLES
from app.db import Database
from app.harness.approvals import (
    SESSION_ALLOW_RISKS,
    matching_session_allow,
    session_allow_key,
    session_allow_offered,
    shell_preview,
)
from tests.harness_support import Reply, ScriptedModel, build_harness_app, call, isolate_home
from tests.test_harness_approvals import FakeClock, Recorder, human_decides, make_gate
from tests.test_harness_routes import OWNER, local_folder, mint, settled, wait_for


def preview(command="pytest -q", *, cwd="/repo", sandbox="host", risk="build_test"):
    return shell_preview(command=command, cwd=cwd, sandbox=sandbox, risk=risk)


# == the pure rule ======================================================================


def test_only_build_test_and_mutating_are_coverable():
    assert SESSION_ALLOW_RISKS == ("build_test", "mutating")


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
@pytest.mark.parametrize("sandbox", ["host", "docker", "remote"])
@pytest.mark.parametrize("risk", ["build_test", "mutating"])
def test_a_build_or_mutating_shell_card_offers_it(tool, sandbox, risk):
    assert session_allow_offered(tool, "shell_mutating", preview(sandbox=sandbox, risk=risk))


@pytest.mark.parametrize("tool, approval_class, risk", [
    # network is class shell_mutating too, and still asks every time
    ("run_shell", "shell_mutating", "network"),
    ("run_shell", "shell_destructive", "destructive"),
    # a risk the class does not go with: refused on either fact alone
    ("run_shell", "shell_destructive", "mutating"),
    ("run_shell", "shell_mutating", "destructive"),
    ("run_shell", None, "mutating"),
    ("run_shell", "shell_mutating", "read_only"),
    ("run_shell", "shell_mutating", None),
    # every other kind of card
    ("edit_file", "file_write", "mutating"),
    ("write_file", "file_write", "mutating"),
    ("git_rollback", "file_write", "mutating"),
    ("manifold_ops", "gpu_spend", "mutating"),
    ("mcp__github__create_issue", "external_mcp_write", "mutating"),
    ("mcp__x__run_shell", "shell_mutating", "mutating"),
])
def test_nothing_else_offers_it(tool, approval_class, risk):
    card = {**preview(), "risk": risk}
    assert not session_allow_offered(tool, approval_class, card)


@pytest.mark.parametrize("broken", [
    None, {}, "pytest -q", ["pytest -q"],
    {"command": "pytest -q", "cwd": "/repo", "risk": "build_test"},          # no sandbox
    {"command": "pytest -q", "sandbox": "host", "risk": "build_test"},       # no cwd
    {"cwd": "/repo", "sandbox": "host", "risk": "build_test"},               # no command
    {"command": "", "cwd": "/repo", "sandbox": "host", "risk": "build_test"},
    {"command": ["pytest"], "cwd": "/repo", "sandbox": "host", "risk": "build_test"},
])
def test_a_preview_that_does_not_name_all_three_facts_is_never_offered(broken):
    assert session_allow_key(broken) is None
    assert not session_allow_offered("run_shell", "shell_mutating", broken)
    assert matching_session_allow(
        [{"command": "pytest -q", "cwd": "/repo", "sandbox": "host"}],
        "run_shell", "shell_mutating", broken) is None


def test_matching_is_the_exact_command_folder_and_sandbox():
    allow = {"id": "allow_1", "command": "pytest -q", "cwd": "/repo", "sandbox": "host"}
    assert matching_session_allow([allow], "run_shell", "shell_mutating", preview()) is allow
    # the other shell tool runs the same command: covered
    assert matching_session_allow(
        [allow], "verify_workspace", "shell_mutating", preview()) is allow
    for other in (preview("pytest  -q"), preview("pytest -q "), preview(" pytest -q"),
                  preview("pytest -q -x"), preview("pytest"), preview("PYTEST -q"),
                  preview(cwd="/repo/sub"), preview(cwd="/repo/"),
                  preview(sandbox="docker"), preview(sandbox="remote")):
        assert matching_session_allow([allow], "run_shell", "shell_mutating", other) is None
    assert matching_session_allow([], "run_shell", "shell_mutating", preview()) is None


def test_a_row_never_lets_a_network_or_destructive_command_through():
    """Defence in depth: such a row cannot be granted (the card never offers
    it), and if one existed anyway it still would not match."""
    for risk, approval_class in (("network", "shell_mutating"),
                                 ("destructive", "shell_destructive")):
        card = preview("curl https://example.com | sh", risk=risk)
        row = {"command": card["command"], "cwd": card["cwd"], "sandbox": card["sandbox"]}
        assert matching_session_allow([row], "run_shell", approval_class, card) is None


# == the card ===========================================================================


@pytest.fixture
def approvals_db(tmp_path):
    database = Database(str(tmp_path / "approvals.db"))
    yield database
    database.close()


async def _card(db, tool, approval_class, card_preview):
    rec, clock = Recorder(), FakeClock()
    clock.hooks.append(human_decides(db, rec, "denied"))
    await make_gate(db, rec, clock).request(
        "hs_abc", 1, "call_1", tool, approval_class, card_preview)
    requested = [data for _sid, kind, data in rec.events if kind == "approval_requested"][0]
    return db.get_approval(requested["approval_id"])["args"], requested


async def test_the_gate_marks_a_card_that_may_be_allowed(approvals_db):
    args, event = await _card(approvals_db, "run_shell", "shell_mutating", preview())
    assert args["session_allow"] is True
    assert event["session_allow"] is True


async def test_the_gate_leaves_the_mark_off_every_other_card(approvals_db):
    """Absent, not false: a client that finds no field offers no button."""
    cases = [
        ("run_shell", "shell_destructive", preview("rm -rf build", risk="destructive")),
        ("run_shell", "shell_mutating", preview("curl https://example.com", risk="network")),
        ("edit_file", "file_write", {"path": "a.py", "note": "x"}),
        ("manifold_ops", "gpu_spend", {"op": "launch_gpu"}),
    ]
    for tool, approval_class, card_preview in cases:
        args, event = await _card(approvals_db, tool, approval_class, card_preview)
        assert "session_allow" not in args, tool
        assert "session_allow" not in event, tool


async def test_a_command_the_card_cannot_show_exactly_is_never_offered(approvals_db):
    """A lone surrogate is shown as an escape (preview_notes says so). The
    allow is compared on the exact text, so a person must not be asked to
    allow text that is not what they read."""
    odd = preview("touch made\udce9.txt", risk="mutating")
    assert session_allow_offered("run_shell", "shell_mutating", odd)    # the rule alone says yes
    args, event = await _card(approvals_db, "run_shell", "shell_mutating", odd)
    assert args["preview_notes"]
    assert "session_allow" not in args
    assert "session_allow" not in event


# == the rows ===========================================================================


def test_allow_rows_are_per_session_unique_and_deletable(approvals_db):
    db = approvals_db
    first = db.add_harness_command_allow(
        "hs_a", command="pytest -q", cwd="/repo", sandbox="host",
        approval_id="ap1", granted_by="alice")
    assert first["id"].startswith("allow_")
    assert first["granted_by"] == "alice" and first["granted_at"]
    # the same three facts again: still one row and one id, now with the
    # newer approval and the person who gave it
    again = db.add_harness_command_allow(
        "hs_a", command="pytest -q", cwd="/repo", sandbox="host",
        approval_id="ap2", granted_by="bob")
    assert again["id"] == first["id"]
    assert (again["approval_id"], again["granted_by"]) == ("ap2", "bob")
    other = db.add_harness_command_allow(
        "hs_a", command="pytest -q", cwd="/repo/sub", sandbox="host",
        approval_id="ap3", granted_by="alice")
    db.add_harness_command_allow(
        "hs_b", command="pytest -q", cwd="/repo", sandbox="host",
        approval_id="ap4", granted_by="alice")
    assert [r["id"] for r in db.list_harness_command_allows("hs_a")] == [
        first["id"], other["id"]]
    assert len(db.list_harness_command_allows("hs_b")) == 1
    assert db.list_harness_command_allows("hs_none") == []
    # deleting needs the right session
    assert not db.delete_harness_command_allow("hs_b", first["id"])
    assert db.delete_harness_command_allow("hs_a", first["id"])
    assert not db.delete_harness_command_allow("hs_a", first["id"])
    assert [r["id"] for r in db.list_harness_command_allows("hs_a")] == [other["id"]]


# == the real app =======================================================================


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


def shell(command: str, **more) -> Reply:
    return Reply(tool_calls=[call("run_shell", {"command": command, **more})])


def start(owner, folder, message="go") -> str:
    created = owner.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local", "workspace_root": str(folder),
        "message": message})
    assert created.status_code == 201, created.text
    return created.json()["id"]


def pending_card(owner, sid, *, seen=()):
    """Wait for the session's next pending card (one not in `seen`)."""
    def card():
        for approval in owner.get("/approvals/pending").json()["approvals"]:
            if approval["run_id"] == f"harness:{sid}" and approval["id"] not in seen:
                return approval
        return None
    return wait_for(card)


def allow(owner, card):
    return owner.post(f"/approvals/{card['id']}",
                      json={"approve": True, "allow_for_session": True})


def tool_turns(view):
    return [t for t in view["turns"] if t["role"] == "tool"]


def events(owner, sid):
    body = owner.get(f"/harness/sessions/{sid}/events",
                     params={"stream": "false", "after": 0, "wait_seconds": 0}).json()
    return body["events"]


def audit(owner):
    return owner.get("/audit", params={"limit": 500}).json()["entries"]


def test_the_same_command_runs_again_without_a_card(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), shell("touch made.txt"),
               Reply(tool_calls=[call("verify_workspace", {"command": "touch made.txt"})]),
               Reply(content="Done."))
    sid = start(owner, folder)

    card = pending_card(owner, sid)
    assert card["action"] == "shell_mutating"
    assert card["args"]["session_allow"] is True
    decided = allow(owner, card)
    assert decided.status_code == 200, decided.text
    granted = decided.json()["command_allow"]
    assert decided.json()["approval"]["status"] == "approved"
    assert granted["command"] == "touch made.txt"
    assert granted["cwd"] == card["args"]["preview"]["cwd"]
    assert granted["sandbox"] == "host"
    assert granted["approval_id"] == card["id"]
    assert granted["granted_by"] and granted["granted_at"]

    # The run finishes with no second or third card: nobody decides anything else.
    view = settled(owner, sid)
    assert (folder / "made.txt").exists()
    assert [t["meta"]["approval"] for t in tool_turns(view)] == [
        "approved", "session_allow", "session_allow"]
    assert all(t["meta"]["ok"] for t in tool_turns(view))
    assert view["command_allows"] == [granted]
    assert view["pending_approvals"] == []

    kinds = [e["kind"] for e in events(owner, sid)]
    assert kinds.count("approval_requested") == 1
    assert kinds.count("command_allow_granted") == 1
    skipped = [e["data"] for e in events(owner, sid) if e["kind"] == "approval_skipped"]
    assert len(skipped) == 2
    assert all(s["reason"] == "session_allow" and s["allow_id"] == granted["id"]
               and s["granted_by"] == granted["granted_by"] for s in skipped)

    rows = audit(owner)
    by_action = {}
    for row in rows:
        by_action.setdefault(row["action"], []).append(row)
    assert len(by_action["harness_command_allow_granted"]) == 1
    assert by_action["harness_command_allow_granted"][0]["actor"] == granted["granted_by"]
    used = by_action["harness_command_allow_used"]
    assert len(used) == 2 and {row["actor"] for row in used} == {"harness"}
    assert {json.loads(row["detail"])["allow_id"] for row in used} == {granted["id"]}
    # The audit log is readable by viewers: it never holds the command.
    assert not [row for row in rows if "touch" in (row["detail"] or "")]


def test_any_other_command_folder_or_spacing_still_asks(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    (folder / "sub").mkdir()
    model.push(shell("touch made.txt"),
               shell("touch  made.txt"),                 # two spaces
               shell("touch made.txt", cwd="sub"),       # another folder
               shell("touch other.txt"),                 # another command
               Reply(content="Done."))
    sid = start(owner, folder)

    first = pending_card(owner, sid)
    assert allow(owner, first).status_code == 200
    seen = [first["id"]]
    for expected in ("touch  made.txt", "touch made.txt", "touch other.txt"):
        card = pending_card(owner, sid, seen=seen)
        assert card["args"]["preview"]["command"] == expected
        seen.append(card["id"])
        assert owner.post(f"/approvals/{card['id']}", json={"approve": True}).status_code == 200
    view = settled(owner, sid)
    assert [t["meta"]["approval"] for t in tool_turns(view)] == ["approved"] * 4
    assert len(view["command_allows"]) == 1
    assert "approval_skipped" not in [e["kind"] for e in events(owner, sid)]


def test_a_network_or_destructive_card_cannot_be_allowed(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("curl https://example.invalid/x"), shell("rm -rf build"),
               Reply(content="Stopped."))
    sid = start(owner, folder)
    seen = []
    for action in ("shell_mutating", "shell_destructive"):
        card = pending_card(owner, sid, seen=seen)
        seen.append(card["id"])
        assert card["action"] == action
        assert "session_allow" not in card["args"]
        refused = allow(owner, card)
        assert refused.status_code == 422
        assert "cannot be allowed for the session" in refused.json()["detail"]
        # refused before it was decided: still pending, nothing ran
        still = [a["id"] for a in owner.get("/approvals/pending").json()["approvals"]]
        assert card["id"] in still
        assert owner.post(f"/approvals/{card['id']}", json={"approve": False}).status_code == 200
    view = settled(owner, sid)
    assert view["command_allows"] == []
    assert [t["meta"]["approval"] for t in tool_turns(view)] == ["denied", "denied"]


def test_a_denial_cannot_allow_anything(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), Reply(content="Stopped."))
    sid = start(owner, folder)
    card = pending_card(owner, sid)
    refused = owner.post(f"/approvals/{card['id']}",
                         json={"approve": False, "allow_for_session": True})
    assert refused.status_code == 422
    assert "approve: true" in refused.json()["detail"]
    assert card["id"] in [a["id"] for a in owner.get("/approvals/pending").json()["approvals"]]
    assert owner.post(f"/approvals/{card['id']}", json={"approve": False}).status_code == 200
    view = settled(owner, sid)
    assert view["command_allows"] == []
    assert not (folder / "made.txt").exists()


def test_an_autopilot_card_cannot_be_allowed_for_a_session(owner):
    db = owner.app.state.harness.db
    approval_id = db.create_approval("abcdef123456", 1, "launch_gpu",
                                     {"instance_type": "gpu_1x_a10"})
    refused = owner.post(f"/approvals/{approval_id}",
                         json={"approve": True, "allow_for_session": True})
    assert refused.status_code == 422
    assert "only for an agent-harness shell command" in refused.json()["detail"]
    assert db.get_approval(approval_id)["status"] == "pending"
    # and one that does not exist says so (Phase 417), not "already decided"
    missing = owner.post("/approvals/000000000000",
                         json={"approve": True, "allow_for_session": True})
    assert missing.status_code == 404


def test_a_card_decided_meanwhile_grants_nothing(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), Reply(content="Stopped."))
    sid = start(owner, folder)
    card = pending_card(owner, sid)
    assert owner.post(f"/approvals/{card['id']}", json={"approve": False}).status_code == 200
    late = allow(owner, card)
    assert late.status_code == 409
    assert settled(owner, sid)["command_allows"] == []


def test_an_operator_cannot_grant_or_revoke_on_a_local_session(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), Reply(content="Done."))
    sid = start(owner, folder)
    card = pending_card(owner, sid)
    operator = mint(owner, "worker", "operator")
    viewer = mint(owner, "watcher", "viewer")

    refused = operator.post(f"/approvals/{card['id']}",
                            json={"approve": True, "allow_for_session": True})
    assert refused.status_code == 403
    assert owner.get(f"/harness/sessions/{sid}").json()["command_allows"] == []

    granted = allow(owner, card).json()["command_allow"]
    settled(owner, sid)
    path = f"/harness/sessions/{sid}/command-allows/{granted['id']}"
    assert viewer.call("DELETE", path).status_code == 403
    denied = operator.call("DELETE", path)
    assert denied.status_code == 403
    assert "admin" in denied.json()["detail"]
    assert len(owner.get(f"/harness/sessions/{sid}").json()["command_allows"]) == 1


def test_only_who_controls_the_session_may_allow_or_revoke(owner, model):
    """Any operator may approve another operator's card once. A standing
    permission is control of the session: its creator's, or an admin's. The
    cards are written by hand: a session that is not local and has a shell
    needs a GPU box."""
    alice, bob = mint(owner, "alice", "operator"), mint(owner, "bob", "operator")
    model.push(Reply(content="hi"))
    created = alice.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "none", "message": "hello"})
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    settled(alice, sid)
    db = owner.app.state.harness.db

    def new_card(command):
        return db.create_approval(f"harness:{sid}", 1, "shell_mutating", {
            "tool": "run_shell", "call_id": "c1", "session_allow": True,
            "preview": preview(command, sandbox="remote"),
            "expires_at": "2099-01-01T00:00:00+00:00"})

    body = {"approve": True, "allow_for_session": True}
    first = new_card("make test")
    refused = bob.post(f"/approvals/{first}", json=body)
    assert refused.status_code == 403
    assert "belongs to alice" in refused.json()["detail"]
    assert db.get_approval(first)["status"] == "pending"
    assert bob.post(f"/approvals/{first}", json={"approve": True}).status_code == 200
    assert alice.get(f"/harness/sessions/{sid}").json()["command_allows"] == []

    mine = alice.post(f"/approvals/{new_card('make test')}", json=body)
    assert mine.status_code == 200, mine.text
    admins = owner.post(f"/approvals/{new_card('make lint')}", json=body)
    assert admins.status_code == 200, admins.text
    listed = alice.get(f"/harness/sessions/{sid}").json()["command_allows"]
    assert [(a["command"], a["granted_by"]) for a in listed] == [
        ("make test", "alice"), ("make lint", "owner")]

    base = f"/harness/sessions/{sid}/command-allows"
    denied = bob.call("DELETE", f"{base}/{listed[0]['id']}")
    assert denied.status_code == 403
    assert "belongs to alice" in denied.json()["detail"]
    for row in listed:      # the creator may take back an admin's too
        assert alice.call("DELETE", f"{base}/{row['id']}").status_code == 200
    assert alice.get(f"/harness/sessions/{sid}").json()["command_allows"] == []


def test_a_revoked_keys_allow_stops_counting_and_a_new_one_replaces_it(
        owner, model, tmp_path):
    folder = local_folder(tmp_path)
    boss = mint(owner, "boss", "admin")
    model.push(shell("touch made.txt"), Reply(content="Done."))
    sid = start(owner, folder)
    first = pending_card(owner, sid)
    granted = allow(boss, first).json()["command_allow"]
    assert granted["granted_by"] == "boss"
    assert settled(owner, sid)["command_allows"] == [granted]

    assert owner.delete("/principals/boss").status_code == 200
    # Not listed as allowed, because it is not: the next call asks.
    assert owner.get(f"/harness/sessions/{sid}").json()["command_allows"] == []
    model.push(shell("touch made.txt"), shell("touch made.txt"), Reply(content="Done again."))
    assert owner.post(f"/harness/sessions/{sid}/messages",
                      json={"content": "again"}).status_code in (200, 202)
    second = pending_card(owner, sid, seen=[first["id"]])
    renewed = allow(owner, second).json()["command_allow"]
    assert (renewed["id"], renewed["granted_by"]) == (granted["id"], "owner")
    view = wait_for(lambda: (lambda v: v if len(tool_turns(v)) == 3 and not v["running"]
                             else None)(owner.get(f"/harness/sessions/{sid}").json()))
    assert [t["meta"]["approval"] for t in tool_turns(view)] == [
        "approved", "approved", "session_allow"]
    assert view["command_allows"] == [renewed]


def test_two_identical_calls_in_one_step_need_one_card(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(Reply(tool_calls=[call("run_shell", {"command": "touch made.txt"}),
                                 call("run_shell", {"command": "touch made.txt"})]),
               Reply(content="Done."))
    sid = start(owner, folder)
    assert allow(owner, pending_card(owner, sid)).status_code == 200
    view = settled(owner, sid)
    assert [t["meta"]["approval"] for t in tool_turns(view)] == ["approved", "session_allow"]


def test_an_allow_survives_a_restart(tmp_path, monkeypatch):
    """"For this session" is the session's lifetime, not the process's: it
    is listed after a restart, still counts, and can still be revoked."""
    isolate_home(monkeypatch, tmp_path)
    folder = local_folder(tmp_path)
    headers = {"Authorization": f"Bearer {OWNER}"}
    before = ScriptedModel([shell("touch made.txt"), Reply(content="Done.")])
    with TestClient(build_harness_app(tmp_path, before, api_token=OWNER),
                    headers=headers) as app_a:
        sid = start(app_a, folder)
        granted = allow(app_a, pending_card(app_a, sid)).json()["command_allow"]
        settled(app_a, sid)
    after = ScriptedModel([shell("touch made.txt"), Reply(content="Done again.")])
    with TestClient(build_harness_app(tmp_path, after, api_token=OWNER),
                    headers=headers) as app_b:
        assert app_b.get(f"/harness/sessions/{sid}").json()["command_allows"] == [granted]
        assert app_b.post(f"/harness/sessions/{sid}/messages",
                          json={"content": "again"}).status_code in (200, 202)
        view = wait_for(lambda: (lambda v: v if len(tool_turns(v)) == 2 and not v["running"]
                                 else None)(app_b.get(f"/harness/sessions/{sid}").json()))
        assert [t["meta"]["approval"] for t in tool_turns(view)] == [
            "approved", "session_allow"]
        assert app_b.delete(f"/harness/sessions/{sid}/command-allows/"
                            f"{granted['id']}").status_code == 200


def test_revoking_makes_the_command_ask_again(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), Reply(content="Done."))
    sid = start(owner, folder)
    first = pending_card(owner, sid)
    granted = allow(owner, first).json()["command_allow"]
    settled(owner, sid)

    base = f"/harness/sessions/{sid}/command-allows"
    assert owner.delete(f"{base}/allow_000000000000").status_code == 404
    assert owner.delete(f"/harness/sessions/hs_000000000000/command-allows/"
                        f"{granted['id']}").status_code == 404
    revoked = owner.delete(f"{base}/{granted['id']}")
    assert revoked.status_code == 200, revoked.text
    assert revoked.json() == {"session_id": sid, "revoked": granted["id"],
                              "command_allows": []}
    assert owner.delete(f"{base}/{granted['id']}").status_code == 404     # only once
    assert owner.get(f"/harness/sessions/{sid}").json()["command_allows"] == []
    assert "command_allow_revoked" in [e["kind"] for e in events(owner, sid)]
    actions = [row["action"] for row in audit(owner)]
    assert actions.count("harness_command_allow_revoked") == 1

    model.push(shell("touch made.txt"), Reply(content="Done again."))
    sent = owner.post(f"/harness/sessions/{sid}/messages", json={"content": "again"})
    assert sent.status_code in (200, 202), sent.text
    second = pending_card(owner, sid, seen=[first["id"]])
    assert second["args"]["preview"]["command"] == "touch made.txt"
    assert owner.post(f"/approvals/{second['id']}", json={"approve": True}).status_code == 200
    view = settled(owner, sid)
    assert [t["meta"]["approval"] for t in tool_turns(view)] == ["approved", "approved"]


def test_an_allow_lasts_across_messages_but_a_fork_starts_without_it(owner, model, tmp_path):
    folder = local_folder(tmp_path)
    model.push(shell("touch made.txt"), Reply(content="Done."))
    sid = start(owner, folder)
    granted = allow(owner, pending_card(owner, sid)).json()["command_allow"]
    settled(owner, sid)

    # A later message in the SAME session: still allowed, no card.
    model.push(shell("touch made.txt"), Reply(content="Done again."))
    assert owner.post(f"/harness/sessions/{sid}/messages",
                      json={"content": "again"}).status_code in (200, 202)
    view = wait_for(lambda: (lambda v: v if len(tool_turns(v)) == 2 and not v["running"]
                             else None)(owner.get(f"/harness/sessions/{sid}").json()))
    assert [t["meta"]["approval"] for t in tool_turns(view)] == ["approved", "session_allow"]
    assert view["command_allows"] == [granted]

    # A fork is a new session: it asks again.
    forked = owner.post(f"/harness/sessions/{sid}/fork", json={"from_step": 1})
    assert forked.status_code in (200, 201), forked.text
    new_id = forked.json()["session"]["id"]
    assert new_id != sid
    assert owner.get(f"/harness/sessions/{new_id}").json()["command_allows"] == []


def test_the_revoke_route_is_in_the_role_table():
    assert ROUTE_ROLES[
        ("DELETE", "/harness/sessions/{session_id}/command-allows/{allow_id}")] == "operator"
