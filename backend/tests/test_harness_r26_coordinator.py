"""Review round 26, the coordinator's share: MCP connections survive a
policy-only edit and a bad save; a huge harness number is clamped; a plain
interrupt never downgrades a cancel; autowake's hold cannot lose a cancel."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.harness.mcp_client import (
    MAX_CALL_TIMEOUT_SECONDS,
    McpClientManager,
    load_mcp_config,
)
from tests.harness_support import Reply, ScriptedModel, make_git_repo
from tests.test_harness_config import load_with
from tests.test_harness_mcp_client import FakeConnectors, make_fake_server, other_tasks
from tests.test_harness_r1_runtime import (  # noqa: F401  (repo, runtimes: fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
)


def _manager(state: dict):
    connectors = FakeConnectors({"fake": make_fake_server})
    manager = McpClientManager(lambda: load_mcp_config(state["text"](), {}),
                               connector=connectors)
    return manager, connectors


def _servers(state: dict, servers: dict) -> None:
    state["text"] = lambda: json.dumps({"mcpServers": servers})


@pytest.mark.parametrize("edit", [{"auto_approve": ["read_thing"]},
                                  {"operators": True},
                                  {"call_timeout_seconds": 30}])
@pytest.mark.parametrize("trigger", ["call", "view", "tools"])
async def test_a_policy_only_edit_never_cuts_a_running_call(edit, trigger):
    """auto_approve and operators are read at every call and a stdio
    server's call timeout is applied per call: none of them is part of the
    connection, so editing one must not close it under another session's
    running call (round 26)."""
    state: dict = {}
    _servers(state, {"fake": {"command": "x"}})
    manager, connectors = _manager(state)
    try:
        dispatched = asyncio.Event()
        running = asyncio.create_task(manager.call(
            "fake", "slow", {"seconds": 0.5}, timeout=20, on_dispatch=dispatched.set))
        await asyncio.wait_for(dispatched.wait(), 10)
        _servers(state, {"fake": {"command": "x", **edit}})
        if trigger == "call":
            assert (await manager.call("fake", "read_thing", {"path": "p"})).ok
        elif trigger == "view":
            view = await manager.view()
            assert view["servers"][0]["connected"] is True
        else:
            specs = await manager.tools("fake")
            if "auto_approve" in edit:
                assert next(s for s in specs if s.name == "read_thing").auto_approved is True
        result = await asyncio.wait_for(running, 20)
        assert (result.ok, result.error_kind) == (True, None), result.text
        assert connectors.opens["fake"] == 1
    finally:
        await manager.close()
    assert other_tasks() == []


async def test_a_changed_command_still_reconnects():
    state: dict = {}
    _servers(state, {"fake": {"command": "x"}})
    manager, connectors = _manager(state)
    try:
        assert (await manager.call("fake", "read_thing", {"path": "1"})).ok
        _servers(state, {"fake": {"command": "y"}})
        assert (await manager.call("fake", "read_thing", {"path": "1"})).ok
        assert connectors.opens["fake"] == 2
    finally:
        await manager.close()


async def test_a_file_that_cannot_be_read_closes_nothing():
    """A bad save is not "every entry was removed": new calls are refused
    while the file is bad, and a running call is left to finish."""
    state: dict = {}
    _servers(state, {"fake": {"command": "x"}})
    manager, connectors = _manager(state)
    try:
        dispatched = asyncio.Event()
        running = asyncio.create_task(manager.call(
            "fake", "slow", {"seconds": 0.5}, timeout=20, on_dispatch=dispatched.set))
        await asyncio.wait_for(dispatched.wait(), 10)
        good = state["text"]
        state["text"] = lambda: good()[:-1]
        view = await manager.view()
        assert view["config_error"]
        refused = await manager.call("fake", "read_thing", {"path": "p"})
        assert refused.ok is False
        state["text"] = good
        result = await asyncio.wait_for(running, 20)
        assert (result.ok, result.error_kind) == (True, None), result.text
        assert connectors.opens["fake"] == 1
        assert (await manager.view())["servers"][0]["connected"] is True
    finally:
        await manager.close()
    assert other_tasks() == []


def test_a_huge_harness_number_is_clamped_to_what_the_code_can_use(tmp_path, caplog):
    """Finite but unusable: 1e12 s is past year 9999 for the approval
    deadline, 1e20 does not fit a SQLite INTEGER (round 26)."""
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, "harness:\n"
                                "  approval_timeout_seconds: 1.0e+12\n"
                                "  mcp_call_timeout_seconds: 1.0e+15\n"
                                "  max_shell_timeout_seconds: 1.0e+200\n"
                                "  shell_timeout_seconds: 1.0e+100\n"
                                "  max_output_tokens: 1.0e+20\n"
                                "  default_context_window: 99999999999999\n"
                                "  read_max_bytes: 1.0e+30\n"
                                "  max_steps_per_run: 1.0e+25\n"
                                "  keep_recent_turns: 1.0e+25\n"
                                "  spill_threshold_bytes: 1.0e+25\n"
                                "  spill_threshold_tokens: 1.0e+25\n"
                                "  spill_head_lines: 1.0e+25\n"
                                "  spill_tail_lines: 1.0e+25\n"
                                "  pinned_max_bytes: 1.0e+25\n"
                                "  checkpoint_max_file_bytes: 1.0e+25\n")
    datetime.now(timezone.utc) + timedelta(seconds=h.approval_timeout_seconds)
    timedelta(seconds=h.mcp_call_timeout_seconds)
    timedelta(seconds=h.max_shell_timeout_seconds)
    assert h.mcp_call_timeout_seconds == MAX_CALL_TIMEOUT_SECONDS
    assert h.shell_timeout_seconds <= h.max_shell_timeout_seconds
    assert h.max_output_tokens == 262144
    assert h.default_context_window == 10_000_000
    for key in ("read_max_bytes", "max_steps_per_run", "keep_recent_turns",
                "spill_threshold_bytes", "spill_threshold_tokens", "spill_head_lines",
                "spill_tail_lines", "pinned_max_bytes", "checkpoint_max_file_bytes"):
        assert 0 < getattr(h, key) <= 2 ** 63 - 1, key
    assert "is above" in caplog.text


def test_the_approval_gate_never_takes_a_timeout_it_cannot_add_to_a_date(tmp_path):
    from app.db import Database
    from app.harness.approvals import ApprovalGate
    db = Database(str(tmp_path / "t.db"))
    gate = ApprovalGate(db, None, audit=lambda *a: None, publish=lambda *a: None,
                        set_status=lambda *a: None, timeout_seconds=1e12)
    datetime.now(timezone.utc) + timedelta(seconds=gate._timeout)


async def test_a_plain_interrupt_never_downgrades_a_cancel(tmp_path, runtimes):  # noqa: F811
    """`cancel: true` is still stopping the run (its mark is set) when a
    plain interrupt arrives: the session must still end cancelled."""
    work = make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})
    model = ScriptedModel([Reply(hang=True)])
    runtime = runtimes(tmp_path, model)
    sid = (await runtime.create_session({"model": "m", **local(work)}, **ADMIN))["id"]
    await runtime.send_message(sid, "go", **ADMIN)
    await asyncio.wait_for(model.hanging.wait(), 20)
    runtime._interrupts[sid] = "cancel"
    out = await runtime.interrupt(sid, cancel=False, **ADMIN)
    row = runtime.db.get_harness_session(sid)
    assert row["status"] == "cancelled"
    assert out["status"] == "cancelled"


def test_no_wait_for_in_the_autowake_hold():
    """autowake's hold is on a harness run's path when an alias is waking:
    asyncio.wait_for can swallow a cancel on Python 3.11 (round 25/26)."""
    source = (Path(__file__).resolve().parents[1] / "app" / "autowake.py").read_text()
    calls = [node.lineno for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Attribute) and node.attr == "wait_for"]
    assert calls == []
