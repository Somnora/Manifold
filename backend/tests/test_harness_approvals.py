"""Phase 119: the harness approval policy, previews and ApprovalGate.

required_class() is walked as a table over every tool / sandbox / risk
combination that matters, with the floors (host commands, external MCP
tools) checked against an EMPTY gated set to prove no config removes them.
ApprovalGate runs against the real Database on tmp_path with a fake clock,
so a 10-minute approval clock costs nothing.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from app.config import HARNESS_APPROVAL_CLASSES, HarnessSettings
from app.db import Database
from app.harness.approvals import (
    APPROVAL_CLASSES, APPROVAL_POLL_SECONDS, DIFF_PREVIEW_MAX_BYTES,
    RISK_LEVELS, SANDBOXES, ApprovalGate, approver_of, audit_writer,
    cap_diff, denied_text, duration_words, effective_gated, expired_text,
    file_write_preview, gpu_spend_preview, is_mcp_tool, mcp_preview,
    ordered_classes, required_class, rollback_preview, shell_preview,
    unified_diff)

ALL = frozenset(APPROVAL_CLASSES)
NONE = frozenset()
DEFAULT = frozenset(HarnessSettings().gated_classes)
SHELL_SANDBOXES = ("host", "docker", "remote")


def rc(tool, *, sandbox="docker", gated=DEFAULT, checkpoints=True,
       covered=True, **kw):
    return required_class(tool, sandbox=sandbox, gated=gated,
                          checkpoints_available=checkpoints,
                          path_covered=covered, **kw)


# -- vocabulary --------------------------------------------------------------

def test_the_classes_are_the_designed_five_and_shared_with_config():
    assert APPROVAL_CLASSES == ("gpu_spend", "shell_mutating",
                                "shell_destructive", "external_mcp_write",
                                "file_write")
    assert APPROVAL_CLASSES is HARNESS_APPROVAL_CLASSES
    assert RISK_LEVELS == ("read_only", "build_test", "mutating", "network",
                           "destructive")
    # file_write is not gated by default: checkpoints make writes undoable.
    assert DEFAULT == {"gpu_spend", "shell_mutating", "shell_destructive",
                       "external_mcp_write"}


# -- required_class: read tools ----------------------------------------------

@pytest.mark.parametrize("tool", ["read_file", "glob_files", "grep_search",
                                  "git_status", "git_diff"])
@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_read_tools_never_ask(tool, sandbox):
    assert rc(tool, sandbox=sandbox, gated=ALL, checkpoints=False,
              covered=False) is None


# -- required_class: shell ---------------------------------------------------

@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
@pytest.mark.parametrize("risk,expected", [
    ("read_only", None),
    ("build_test", "shell_mutating"),
    ("mutating", "shell_mutating"),
    ("network", "shell_mutating"),
    ("destructive", "shell_destructive"),
])
@pytest.mark.parametrize("gated", [NONE, DEFAULT, ALL],
                         ids=["nothing-gated", "default", "all"])
def test_host_floor_asks_whatever_is_gated(tool, risk, expected, gated):
    # Owner decision 1: on the host, anything not plainly read-only asks,
    # even with every configurable class switched off.
    assert rc(tool, sandbox="host", gated=gated, risk_level=risk) == expected


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
@pytest.mark.parametrize("risk,gated,expected", [
    ("read_only", ALL, None),
    # Build/test runs free in the repo-only, no-network container.
    ("build_test", ALL, None),
    ("build_test", NONE, None),
    ("mutating", DEFAULT, "shell_mutating"),
    ("mutating", NONE, None),
    ("network", DEFAULT, "shell_mutating"),
    ("network", NONE, None),
    ("destructive", DEFAULT, "shell_destructive"),
    ("destructive", NONE, None),
    # The two shell classes are independent gates.
    ("destructive", frozenset({"shell_mutating"}), None),
    ("mutating", frozenset({"shell_destructive"}), None),
])
def test_docker_table(tool, risk, gated, expected):
    assert rc(tool, sandbox="docker", gated=gated, risk_level=risk) == expected


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
@pytest.mark.parametrize("risk,gated,expected", [
    ("read_only", ALL, None),
    # DESIGN 20.5: a GPU box has the network and persistent data, so a
    # test run there is gated like any mutating command.
    ("build_test", DEFAULT, "shell_mutating"),
    ("build_test", NONE, None),
    ("mutating", DEFAULT, "shell_mutating"),
    ("mutating", NONE, None),
    ("network", DEFAULT, "shell_mutating"),
    ("destructive", DEFAULT, "shell_destructive"),
    ("destructive", NONE, None),
])
def test_remote_table(tool, risk, gated, expected):
    assert rc(tool, sandbox="remote", gated=gated, risk_level=risk) == expected


@pytest.mark.parametrize("risk", [None, "", "safe", "READ_ONLY"])
def test_a_shell_call_without_a_known_risk_is_refused(risk):
    with pytest.raises(ValueError, match="risk level"):
        rc("run_shell", sandbox="host", risk_level=risk)


def test_a_shell_call_in_a_session_without_a_workspace_is_refused():
    with pytest.raises(ValueError, match="workspace"):
        rc("run_shell", sandbox="none", risk_level="read_only")


# -- required_class: file writes and rollback --------------------------------

@pytest.mark.parametrize("tool", ["edit_file", "write_file"])
@pytest.mark.parametrize("gated,checkpoints,covered,expected", [
    # Checkpointed and covered: undoable, so it runs.
    (DEFAULT, True, True, None),
    (NONE, True, True, None),
    # file_write gated on request.
    (DEFAULT | {"file_write"}, True, True, "file_write"),
    # No checkpoints for this session (not a repo, subdir root).
    (DEFAULT, False, True, "file_write"),
    (NONE, False, True, "file_write"),
    # Checkpoints exist, but not for THIS path (ignored, nested repo, big).
    (DEFAULT, True, False, "file_write"),
    (NONE, True, False, "file_write"),
    # Coverage unknown fails closed.
    (DEFAULT, True, None, "file_write"),
])
def test_file_writes_ask_unless_a_checkpoint_covers_the_path(
        tool, gated, checkpoints, covered, expected):
    assert rc(tool, sandbox="host", gated=gated, checkpoints=checkpoints,
              covered=covered) == expected


@pytest.mark.parametrize("gated,expected", [
    (DEFAULT, None), (NONE, None), (ALL, "file_write")])
def test_rollback_asks_only_when_file_write_is_gated(gated, expected):
    # A rollback takes a safety checkpoint first, so it is itself undoable.
    assert rc("git_rollback", sandbox="host", gated=gated, checkpoints=True,
              covered=None) == expected


# -- required_class: manifold_ops --------------------------------------------

@pytest.mark.parametrize("op", ["launch_gpu", "run_job"])
def test_spend_ops_are_gpu_spend(op):
    assert rc("manifold_ops", op=op, gated=DEFAULT) == "gpu_spend"
    assert rc("manifold_ops", op=op, gated=NONE) is None


@pytest.mark.parametrize("op", [
    "list_instances", "list_instance_types", "list_files", "get_launch_status",
    "list_templates", "get_job_status", "get_job_logs", "get_job_results", "sync_outputs",
    "spend_summary", "list_models"])
def test_read_ops_never_ask(op):
    assert rc("manifold_ops", op=op, gated=ALL) is None


def test_terminate_is_ungated_even_with_every_class_gated():
    # DESIGN 20.5: termination rescues first and is never forced; an
    # unanswered approval would keep the GPU billing.
    assert rc("manifold_ops", op="terminate_instance", gated=ALL) is None


@pytest.mark.parametrize("op", [None, "", "launch", "terminate_all"])
def test_an_unknown_op_is_refused(op):
    with pytest.raises(ValueError, match="manifold_ops"):
        rc("manifold_ops", op=op)


# -- required_class: external MCP tools --------------------------------------

@pytest.mark.parametrize("gated", [NONE, DEFAULT, ALL])
def test_mcp_tools_ask_unless_auto_approved(gated):
    tool = "mcp__github__create_issue"
    # Owner decision 4: a floor, even with external_mcp_write not gated.
    assert rc(tool, gated=gated, mcp_auto_approved=False) == \
        "external_mcp_write"
    assert rc(tool, gated=gated, mcp_auto_approved=None) == \
        "external_mcp_write"
    assert rc(tool, gated=gated, mcp_auto_approved=True) is None


@pytest.mark.parametrize("name,expected", [
    ("mcp__github__create_issue", True),
    ("mcp__docs__search__deep", True),
    ("mcp__github__", False),
    ("mcp____tool", False),
    ("mcp__github", False),
    ("run_shell", False),
])
def test_mcp_names(name, expected):
    assert is_mcp_tool(name) is expected


# -- required_class: refusals ------------------------------------------------

def test_unknown_tools_sandboxes_and_classes_are_refused():
    with pytest.raises(ValueError, match="unknown tool"):
        rc("delete_everything")
    with pytest.raises(ValueError, match="unknown sandbox"):
        rc("read_file", sandbox="vm")
    with pytest.raises(ValueError, match="gated"):
        rc("read_file", gated=frozenset({"gpu_spend", "nuclear"}))


# -- effective_gated ---------------------------------------------------------

def test_a_request_can_add_gates():
    gated = effective_gated(HarnessSettings().gated_classes, ["file_write"])
    assert gated == DEFAULT | {"file_write"}
    assert isinstance(gated, frozenset)


def test_a_request_cannot_remove_gates():
    config = HarnessSettings().gated_classes
    assert effective_gated(config, []) == DEFAULT
    assert effective_gated(config, None) == DEFAULT
    # Naming a class already gated changes nothing.
    assert effective_gated(config, ["gpu_spend"]) == DEFAULT


def test_unknown_requested_classes_are_named_in_the_error():
    with pytest.raises(ValueError) as err:
        effective_gated(HarnessSettings().gated_classes,
                        ["file_write", "nope", "also_nope", "nope"])
    message = str(err.value)
    assert "nope" in message and "also_nope" in message
    assert "Known: gpu_spend" in message


def test_config_classes_the_loader_already_cleaned_are_used_as_given():
    assert effective_gated((), ["file_write"]) == {"file_write"}
    assert effective_gated(("gpu_spend", "bogus"), []) == {"gpu_spend"}


def test_ordered_classes_is_deterministic():
    assert ordered_classes({"file_write", "gpu_spend"}) == \
        ["gpu_spend", "file_write"]
    assert ordered_classes(ALL) == list(APPROVAL_CLASSES)


# -- previews ----------------------------------------------------------------

def test_shell_preview_docker_says_no_network():
    preview = shell_preview(command="pip install x", cwd="/repo",
                            sandbox="docker", risk="network",
                            reasons=["pip install downloads"],
                            files_changed_by_session=["a.py"])
    assert set(preview) == {"command", "cwd", "sandbox", "risk", "network",
                            "note"}
    assert preview["network"] == "none"
    assert "no network" in preview["note"]
    assert "will most likely fail" in preview["note"]
    assert "pip install downloads" in preview["note"]


def test_shell_preview_host_shows_session_changes_only_when_known():
    preview = shell_preview(command="make install", cwd="/repo",
                            sandbox="host", risk="mutating",
                            files_changed_by_session=["a.py", "b.py"])
    assert preview == {
        "command": "make install", "cwd": "/repo", "sandbox": "host",
        "risk": "mutating", "files_changed_by_session": ["a.py", "b.py"],
        "note": preview["note"]}
    assert "no sandbox" in preview["note"]
    assert preview["note"].endswith("It may change files or settings.")
    unknown = shell_preview(command="make install", cwd="/repo",
                            sandbox="host", risk="mutating")
    assert "files_changed_by_session" not in unknown
    assert "network" not in unknown


def test_shell_preview_remote_has_no_invented_fields():
    preview = shell_preview(command="pytest", cwd="/workspace/ephemeral",
                            sandbox="remote", risk="build_test",
                            files_changed_by_session=["x"])
    assert set(preview) == {"command", "cwd", "sandbox", "risk", "note"}
    assert "GPU instance" in preview["note"]


def test_unified_diff_shapes():
    created = unified_diff("new.txt", None, "one\ntwo\n")
    assert created.startswith("--- /dev/null\n+++ b/new.txt\n")
    assert "+one\n+two\n" in created
    changed = unified_diff("a.txt", "x\ny\n", "x\nz")
    assert changed.startswith("--- a/a.txt\n+++ b/a.txt\n")
    assert "-y\n" in changed
    assert "+z\n\\ No newline at end of file\n" in changed
    assert unified_diff("a.txt", "same\n", "same\n") == ""


def test_file_write_preview_caps_the_diff_at_8_kb_on_a_line_boundary():
    old = "".join(f"old line {i}\n" for i in range(2000))
    new = "".join(f"new line {i}\n" for i in range(2000))
    full = unified_diff("big.txt", old, new)
    assert len(full.encode()) > DIFF_PREVIEW_MAX_BYTES
    preview = file_write_preview(path="big.txt", diff=full,
                                 checkpoint_available=True)
    diff = preview["diff"]
    assert len(diff.encode()) <= DIFF_PREVIEW_MAX_BYTES
    body, marker = diff.rsplit("[diff truncated", 1)
    assert full.startswith(body) and body.endswith("\n")
    assert f"of {len(full.encode())} bytes]" in marker
    assert preview["checkpoint"] == "available"


def test_cap_diff_inside_one_long_multibyte_line():
    diff = "+" + "é" * 10_000 + "\n"
    capped = cap_diff(diff)
    assert len(capped.encode()) <= DIFF_PREVIEW_MAX_BYTES
    assert "�" not in capped
    assert cap_diff("small\n") == "small\n"


def test_file_write_preview_checkpoint_states():
    assert file_write_preview(
        path="a", diff="d", checkpoint_available=False,
        checkpoint_reason="ignored")["checkpoint"] == "unavailable: ignored"
    assert file_write_preview(
        path="a", diff="d", checkpoint_available=False)["checkpoint"] == \
        "unavailable"
    # No diff known: the key is absent, not an empty string.
    assert file_write_preview(path="a", diff=None,
                              checkpoint_available=True) == {
        "path": "a", "checkpoint": "available"}


def test_gpu_spend_preview_leaves_unknowns_out():
    assert gpu_spend_preview(op="launch_gpu", instance_type="gpu_1x_a10",
                             region="us-east-1", hourly_rate_usd=0.75,
                             filesystem="data") == {
        "op": "launch_gpu", "instance_type": "gpu_1x_a10",
        "region": "us-east-1", "hourly_rate_usd": 0.75, "filesystem": "data"}
    assert gpu_spend_preview(op="launch_gpu") == {"op": "launch_gpu"}
    for not_a_rate in (None, float("nan"), float("inf"), -1.0, True, "0.75"):
        assert "hourly_rate_usd" not in gpu_spend_preview(
            op="launch_gpu", hourly_rate_usd=not_a_rate)
    # A real zero price is a known price.
    assert gpu_spend_preview(op="launch_gpu",
                             hourly_rate_usd=0)["hourly_rate_usd"] == 0.0
    assert gpu_spend_preview(op="run_job", instance_id="i-1",
                             template="vllm-serve") == {
        "op": "run_job", "instance_id": "i-1", "template": "vllm-serve"}
    with pytest.raises(ValueError):
        gpu_spend_preview(op="terminate_instance")


def test_mcp_preview_shows_only_reported_hints():
    preview = mcp_preview(server="github", tool="create_issue",
                          arguments={"title": "x"},
                          hints={"readOnlyHint": True,
                                 "destructiveHint": None,
                                 "title": "Create issue"})
    assert preview == {"server": "github", "tool": "create_issue",
                       "arguments": {"title": "x"},
                       "server_hints": {"readOnlyHint": True}}
    assert "server_hints" not in mcp_preview(server="s", tool="t",
                                             arguments={}, hints=None)
    assert "server_hints" not in mcp_preview(
        server="s", tool="t", arguments={}, hints={"destructiveHint": None})


def test_rollback_preview():
    assert rollback_preview(checkpoint_id="ckpt_1")["checkpoint_id"] == \
        "ckpt_1"
    full = rollback_preview(checkpoint_id="ckpt_1", step_index=4,
                            git_ref="refs/manifold/checkpoints/hs_1/4")
    assert full["step_index"] == 4 and "safety checkpoint" in full["note"]


# -- outcome texts -----------------------------------------------------------

@pytest.mark.parametrize("seconds,words", [
    (600, "10 minutes"), (90, "1.5 minutes"), (60, "1 minute"),
    (30, "30 seconds"), (1, "1 second"), (3600, "60 minutes")])
def test_duration_words(seconds, words):
    assert duration_words(seconds) == words


def test_outcome_texts():
    assert denied_text("shell_mutating", "alice") == (
        "DENIED by alice: shell_mutating. The action did not run. Do not "
        "retry it unchanged; adapt your approach or ask the user.")
    assert denied_text("gpu_spend").startswith("DENIED: gpu_spend. ")
    assert expired_text(600) == ("No human decision within 10 minutes; "
                                 "treated as denied. The action did not run.")


# -- ApprovalGate ------------------------------------------------------------

START = datetime(2026, 12, 11, 12, 0, 0, 250_000, tzinfo=timezone.utc)


class FakeClock:
    """now() and sleep() for the gate: each sleep advances time instantly
    and then runs the hooks (a hook plays the human deciding)."""

    def __init__(self):
        self.t = START
        self.sleeps: list[float] = []
        self.hooks: list = []

    def now(self):
        return self.t

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += timedelta(seconds=seconds)
        for hook in list(self.hooks):
            hook(len(self.sleeps))


class Recorder:
    """publish, set_status and the notifier, recording every call."""

    def __init__(self):
        self.events: list[tuple[str, str, dict]] = []
        self.statuses: list[tuple[str, str]] = []
        self.notes: list[dict] = []
        self.fail_status: str | None = None

    def publish(self, session_id, kind, data):
        self.events.append((session_id, kind, data))
        return len(self.events)

    def set_status(self, session_id, status):
        if status == self.fail_status:
            raise RuntimeError("status write failed")
        self.statuses.append((session_id, status))

    def notify(self, kind, title, body="", ref=None):
        self.notes.append({"kind": kind, "title": title, "body": body,
                           "ref": ref})
        return "n1"

    def kinds(self):
        return [kind for _, kind, _ in self.events]


@pytest.fixture
def approvals_db(tmp_path):
    database = Database(str(tmp_path / "approvals.db"))
    yield database
    database.close()


def make_gate(db, rec, clock, *, timeout=600.0, by="alice"):
    return ApprovalGate(db, rec, audit=audit_writer(db, by=by),
                        publish=rec.publish, set_status=rec.set_status,
                        timeout_seconds=timeout, sleep=clock.sleep,
                        now=clock.now)


def harness_audit(db):
    """Harness audit rows, oldest first, with the detail decoded."""
    rows = list(reversed(db.list_audit(actor="harness")))
    return [(r["action"], json.loads(r["detail"])) for r in rows]


def human_decides(db, rec, status, *, who="alice"):
    """What POST /approvals/{id} does: decide, then audit who did it."""
    def hook(_n):
        approval_id = rec.events[0][2]["approval_id"]
        if db.decide_approval(approval_id, status):
            db.record_audit(who, f"approval_{status}",
                            f"approval {approval_id}")
    return hook


PREVIEW = shell_preview(command="rm -rf build", cwd="/repo", sandbox="host",
                        risk="destructive")


async def test_gate_approve_runs_the_whole_protocol(approvals_db):
    db, rec, clock = approvals_db, Recorder(), FakeClock()
    clock.hooks.append(human_decides(db, rec, "approved"))
    gate = make_gate(db, rec, clock)

    result = await gate.request("hs_abc", 3, "call_1", "run_shell",
                                "shell_destructive", PREVIEW)

    assert result == "approved"
    approval_id = rec.events[0][2]["approval_id"]
    row = db.get_approval(approval_id)
    assert row["run_id"] == "harness:hs_abc"
    assert row["seq"] == 3
    assert row["action"] == "shell_destructive"
    assert row["status"] == "approved"
    # Whole seconds: the card and the gate agree on the instant.
    assert row["args"] == {"tool": "run_shell", "call_id": "call_1",
                           "preview": PREVIEW,
                           "expires_at": "2026-12-11T12:10:00+00:00"}
    assert rec.events == [
        ("hs_abc", "approval_requested", {
            "approval_id": approval_id, "call_id": "call_1",
            "approval_class": "shell_destructive", "preview": PREVIEW,
            "expires_at": "2026-12-11T12:10:00+00:00"}),
        ("hs_abc", "approval_decided",
         {"approval_id": approval_id, "status": "approved"}),
    ]
    assert rec.statuses == [("hs_abc", "waiting_approval"),
                            ("hs_abc", "running")]
    assert harness_audit(db) == [
        ("harness_approval_requested",
         {"session": "hs_abc", "approval_id": approval_id,
          "class": "shell_destructive", "tool": "run_shell", "by": "alice"})]
    assert rec.notes == [{
        "kind": "approval_requested",
        "title": "An agent wants to run a command that may destroy something",
        "body": rec.notes[0]["body"], "ref": approval_id}]
    body = rec.notes[0]["body"]
    assert body.endswith("auto-denies after 10 minutes.")
    # The bell is viewer-readable: no command text in it.
    assert "rm -rf" not in body and "/repo" not in body
    assert clock.sleeps == [APPROVAL_POLL_SECONDS]


async def test_gate_stores_the_mcp_server_only_when_given(approvals_db):
    db, rec, clock = approvals_db, Recorder(), FakeClock()
    clock.hooks.append(human_decides(db, rec, "approved"))
    preview = mcp_preview(server="github", tool="create_issue",
                          arguments={"title": "t"})
    await make_gate(db, rec, clock).request(
        "hs_m", 1, "c1", "mcp__github__create_issue", "external_mcp_write",
        preview, server="github")
    assert db.get_approval(rec.events[0][2]["approval_id"])["args"][
        "server"] == "github"

    rec2, clock2 = Recorder(), FakeClock()
    clock2.hooks.append(human_decides(db, rec2, "approved"))
    await make_gate(db, rec2, clock2).request(
        "hs_m", 2, "c2", "run_shell", "shell_mutating", PREVIEW)
    assert "server" not in db.get_approval(
        rec2.events[0][2]["approval_id"])["args"]


async def test_gate_deny_and_who_denied(approvals_db):
    db, rec, clock = approvals_db, Recorder(), FakeClock()
    clock.hooks.append(human_decides(db, rec, "denied", who="bob"))
    result = await make_gate(db, rec, clock).request(
        "hs_d", 2, "call_9", "run_shell", "shell_mutating", PREVIEW)
    assert result == "denied"
    approval_id = rec.events[0][2]["approval_id"]
    assert approver_of(db, approval_id) == "bob"
    assert denied_text("shell_mutating", approver_of(db, approval_id)) \
        .startswith("DENIED by bob: shell_mutating.")
    assert rec.kinds() == ["approval_requested", "approval_decided"]
    assert rec.events[1][2]["status"] == "denied"
    assert rec.statuses[-1] == ("hs_d", "running")
    assert [a for a, _ in harness_audit(db)] == ["harness_approval_requested"]


async def test_gate_expires_an_unanswered_card(approvals_db):
    db, rec, clock = approvals_db, Recorder(), FakeClock()
    result = await make_gate(db, rec, clock, timeout=5).request(
        "hs_e", 4, "call_2", "manifold_ops", "gpu_spend",
        gpu_spend_preview(op="launch_gpu", instance_type="gpu_1x_a10"))

    assert result == "expired"
    approval_id = rec.events[0][2]["approval_id"]
    row = db.get_approval(approval_id)
    assert row["status"] == "expired" and row["decided_at"]
    # A human who answers after the clock ran out is refused by the store.
    assert db.decide_approval(approval_id, "approved") is False
    assert db.get_approval(approval_id)["status"] == "expired"
    # Polled every 0.5 s until the deadline (12:00:05) had passed.
    assert set(clock.sleeps) == {0.5} and len(clock.sleeps) == 10
    assert clock.now() >= datetime(2026, 12, 11, 12, 0, 5,
                                   tzinfo=timezone.utc)
    assert rec.kinds() == ["approval_requested", "approval_decided"]
    assert rec.events[1][2] == {"approval_id": approval_id,
                                "status": "expired"}
    assert rec.statuses == [("hs_e", "waiting_approval"),
                            ("hs_e", "running")]
    assert harness_audit(db) == [
        ("harness_approval_requested",
         {"session": "hs_e", "approval_id": approval_id,
          "class": "gpu_spend", "tool": "manifold_ops", "by": "alice"}),
        ("harness_approval_expired",
         {"session": "hs_e", "approval_id": approval_id,
          "class": "gpu_spend", "tool": "manifold_ops", "by": "alice",
          "reason": "timeout"}),
    ]
    assert rec.notes[0]["body"].endswith("auto-denies after 5 seconds.")


class RacingDb:
    """The real Database, except that a human approves the card in the
    instant between the gate's last read and its expiry."""

    def __init__(self, inner):
        self.inner = inner
        self.raced = False

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def decide_approval(self, approval_id, status):
        if status == "expired" and not self.raced:
            self.raced = True
            self.inner.decide_approval(approval_id, "approved")
        return self.inner.decide_approval(approval_id, status)


async def test_a_decision_in_the_last_instant_is_honoured(approvals_db):
    db, rec, clock = RacingDb(approvals_db), Recorder(), FakeClock()
    result = await make_gate(db, rec, clock, timeout=1).request(
        "hs_r", 1, "c", "run_shell", "shell_mutating", PREVIEW)
    assert result == "approved"
    assert rec.events[-1][2]["status"] == "approved"
    assert [a for a, _ in harness_audit(approvals_db)] == [
        "harness_approval_requested"]


async def test_cancel_expires_the_card_then_reraises(approvals_db):
    db, rec = approvals_db, Recorder()
    waiting = asyncio.Event()

    async def hang(_seconds):
        waiting.set()
        await asyncio.Event().wait()

    gate = ApprovalGate(db, rec, audit=audit_writer(db, by="alice"),
                        publish=rec.publish, set_status=rec.set_status,
                        timeout_seconds=600, sleep=hang,
                        now=FakeClock().now)
    task = asyncio.create_task(gate.request(
        "hs_c", 5, "call_3", "run_shell", "shell_mutating", PREVIEW))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    approval_id = rec.events[0][2]["approval_id"]
    assert db.get_approval(approval_id)["status"] == "expired"
    assert db.decide_approval(approval_id, "approved") is False
    assert rec.kinds() == ["approval_requested", "approval_decided"]
    assert rec.events[1][2]["status"] == "expired"
    # The interrupt owns the status now: the gate never says "running".
    assert rec.statuses == [("hs_c", "waiting_approval")]
    assert harness_audit(db)[-1] == (
        "harness_approval_expired",
        {"session": "hs_c", "approval_id": approval_id,
         "class": "shell_mutating", "tool": "run_shell", "by": "alice",
         "reason": "cancelled"})


async def test_an_error_while_waiting_never_leaves_a_pending_card(
        approvals_db):
    db, rec, clock = approvals_db, Recorder(), FakeClock()
    rec.fail_status = "waiting_approval"
    with pytest.raises(RuntimeError, match="status write failed"):
        await make_gate(db, rec, clock).request(
            "hs_x", 1, "c", "run_shell", "shell_mutating", PREVIEW)
    approval_id = rec.events[0][2]["approval_id"]
    assert db.get_approval(approval_id)["status"] == "expired"
    assert rec.kinds() == ["approval_requested", "approval_decided"]
    assert harness_audit(db)[-1][1]["reason"] == "error"


class NoCardsDb:
    def create_approval(self, *args):
        raise AssertionError("no card may be created")


async def test_an_unknown_class_creates_no_card():
    rec, clock = Recorder(), FakeClock()
    gate = ApprovalGate(NoCardsDb(), rec, audit=lambda a, d: None,
                        publish=rec.publish, set_status=rec.set_status,
                        timeout_seconds=600, sleep=clock.sleep, now=clock.now)
    with pytest.raises(ValueError, match="unknown approval class"):
        await gate.request("hs", 0, "c", "run_shell", "shell_scary", {})
    assert rec.events == [] and rec.notes == []


def test_the_gate_needs_a_positive_timeout(approvals_db):
    rec = Recorder()
    for bad in (0, -1, None):
        with pytest.raises(ValueError):
            ApprovalGate(approvals_db, rec, audit=lambda a, d: None,
                         publish=rec.publish, set_status=rec.set_status,
                         timeout_seconds=bad)


def test_audit_writer_leaves_an_unknown_principal_out(approvals_db):
    audit_writer(approvals_db, by=None)("harness_x", {"session": "hs_1"})
    audit_writer(approvals_db, by="carol")("harness_y", {"session": "hs_1"})
    assert harness_audit(approvals_db) == [
        ("harness_x", {"session": "hs_1"}),
        ("harness_y", {"session": "hs_1", "by": "carol"})]


def test_approver_is_none_when_nobody_recorded_it(approvals_db):
    approval_id = approvals_db.create_approval("harness:hs_1", 0,
                                               "gpu_spend", {})
    assert approver_of(approvals_db, approval_id) is None
    approvals_db.decide_approval(approval_id, "denied")
    assert approver_of(approvals_db, approval_id) is None
