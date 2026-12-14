"""Phase 119, review round 3: the MCP bridge, the guide and the skill recipe
say what the code does.

- conf17: a session paused `access_revoked` because one of its MCP servers
  was disabled, removed or closed to operators may still be ROLLED BACK.
  runtime.rollback re-checks only the local root and the sandbox
  (`mcp=False`, a recorded choice: a rollback touches the workspace, never
  an MCP server). Resume, send and fork are refused. The bridge docstrings
  and docs/agent-harness.md used to say rollback was refused too, and that
  only an admin's restore could unblock a session paused because a server
  was closed to operators (an admin may continue it at once).
- Same class, found in the docs truth pass of this round:
  - the guide said a change to `harness.local_roots` applies to existing
    sessions at their next message; config.yaml is read when the backend
    starts, so it applies after a restart (mcp_servers.json is re-read on
    every use, so its changes do apply at once);
  - the guide said the model's own git commands "never run without
    asking"; in Docker and on a GPU box they ask only while shell_mutating
    is gated (on this machine they always ask);
  - the guide said a paused session's `resume` always continues; for
    context_exhausted it tries again and pauses again when what must be
    kept still does not fit.

Everything runs against a ScriptedModel, a temp git repository, an
in-memory MCP server and a temp SQLite file. No network, no Docker, no SSH.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
from pathlib import Path

import pytest

import app.mcp_server as mcp_server
from app.harness import HarnessError
from app.harness.approvals import required_class
from app.harness.risk import classify
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
    wait_until,
)

ADMIN = {"principal": "root-admin", "role": "admin"}
APP_PY = "def add(a, b):\n    return a + b\n"
DOCS = Path(__file__).resolve().parents[2] / "docs"
GUIDE = DOCS / "agent-harness.md"
SKILL = DOCS / "manifold-skill.md"


# -- helpers (local: the shared helper files belong to other fixers) ---------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    return make_git_repo(tmp_path / "repo", {"app.py": APP_PY, "README.md": "hello\n"})


@pytest.fixture
async def runtimes():
    """make(tmp_path, model, **overrides) -> HarnessRuntime; each one is
    stopped and its database closed at the end."""
    made = []

    def make(tmp_path, model=None, **overrides):
        runtime = build_runtime(tmp_path, model, **overrides)
        made.append(runtime)
        return runtime
    yield make
    for runtime in made:
        await runtime.stop()
    for runtime in made:
        runtime.db.close()


def mcp_manager(servers: dict):
    from tests.test_harness_mcp_client import make_fake_server, make_manager

    manager, _ = make_manager(servers, {name: make_fake_server for name in servers})
    return manager


def reload_mcp_config(manager, servers: dict) -> None:
    """The admin edits mcp_servers.json (the manager re-reads it on every use)."""
    from tests.test_harness_mcp_client import loader_for

    manager._loader = loader_for(servers)


def audits(runtime, action: str) -> list[dict]:
    rows = [r for r in runtime.db.list_audit(limit=1000) if r["action"] == action]
    return [json.loads(r["detail"]) for r in reversed(rows)]


def flat(text: str) -> str:
    return " ".join(text.split())


def doc_of(tool) -> str:
    return flat(inspect.getdoc(tool) or "")


def skill_recipe() -> str:
    text = flat(SKILL.read_text())
    return text[text.index("### Agent harness sessions"):text.index("### Browse files")]


# == conf17: an MCP-server revocation does not block a rollback ===========================


async def test_conf17_a_disabled_mcp_server_blocks_resume_send_and_fork_but_not_rollback(
        tmp_path, repo, runtimes):
    """conf17, the behaviour the corrected docs describe: with the session's
    MCP server disabled, resume, send and fork are refused (409) and
    audited, while a rollback runs and restores the file. Revoking the
    local root as well DOES refuse the rollback (409): that check stays."""
    manager = mcp_manager({"fake": {"command": "fake-mcp", "auto_approve": ["read_thing"]}})
    go = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "x"})], wait_for=go),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo),
             "mcp_servers": ["fake"]}, **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "edit, then read", **ADMIN)
        await wait_until(lambda: len(model.payloads) >= 2)
        reload_mcp_config(manager, {"fake": {"command": "fake-mcp", "enabled": False,
                                             "auto_approve": ["read_thing"]}})
        go.set()
        row = await wait_run_end(runtime, sid)
        assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
        assert "MCP server fake is disabled" in row["last_error"]
        assert "a - b" in (repo / "app.py").read_text()

        for attempt in (lambda: runtime.resume(sid, **ADMIN),
                        lambda: runtime.send_message(sid, "again", **ADMIN),
                        lambda: runtime.fork(sid, 0, **ADMIN)):
            with pytest.raises(HarnessError) as refused:
                await attempt()
            assert refused.value.status == 409
            assert "MCP server fake is disabled" in refused.value.message
        refusals = [r for r in audits(runtime, "harness_access_refused")
                    if r["at"] != "tool_call"]
        assert [(r["at"], r["check"]) for r in refusals] == [
            ("resume", "mcp_server"), ("send_message", "mcp_server"), ("fork", "mcp_server")]

        # The rollback is NOT refused: it touches only the workspace.
        (checkpoint,) = [c for c in runtime.db.list_harness_checkpoints(sid)
                         if c["kind"] == "auto"]
        result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
        assert result["performed"] is True and result["ok"] is True
        assert result["restored_files"] == ["app.py"]
        assert (repo / "app.py").read_text() == APP_PY
        assert not [r for r in audits(runtime, "harness_access_refused")
                    if r["at"] == "rollback"]

        # A revoked local root still refuses it.
        runtime.hs = dataclasses.replace(runtime.hs, local_roots=())
        with pytest.raises(HarnessError) as refused:
            await runtime.rollback(sid, result["safety_checkpoint_id"], **ADMIN)
        assert refused.value.status == 409
        assert "Local workspaces are off" in refused.value.message
        assert (repo / "app.py").read_text() == APP_PY
        assert audits(runtime, "harness_access_refused")[-1]["check"] == "workspace"
    finally:
        await manager.close()


def test_conf17_the_bridge_says_which_access_revoked_causes_block_a_rollback():
    """conf17: harness_wait_events used to list harness_rollback among the
    tools refused for ANY access_revoked cause, an MCP server included."""
    wait_doc = doc_of(mcp_server.harness_wait_events)
    assert "harness_fork and harness_rollback are refused" not in wait_doc
    # Resume and send are refused for every cause, fork for the config
    # causes (round 16: a revoked creator key is continued by an admin fork) ...
    assert "harness_resume and harness_send_message are refused (409)" in wait_doc
    # ... rollback only for the workspace ones, and the doc says so.
    assert ("harness_rollback is refused (409) only when the local root or sandbox "
            "was revoked") in wait_doc
    assert "a revoked MCP server does not block it" in wait_doc
    # An operator meets 403 for an admin-only server; an admin may go on.
    assert "403" in wait_doc and "an admin may continue the session" in wait_doc

    rollback_doc = doc_of(mcp_server.harness_rollback)
    assert "access_revoked" in rollback_doc
    assert "local root or sandbox" in rollback_doc
    assert "a revoked MCP server does not block it" in rollback_doc

    fork_doc = doc_of(mcp_server.harness_fork)
    assert "access_revoked" in fork_doc and "409" in fork_doc

    resume_doc = doc_of(mcp_server.harness_resume)
    # The old text said an admin had to restore the server first, which is
    # not true for a server merely closed to operators.
    assert "or 403 for an admin-only MCP server) until an admin restores" not in resume_doc
    assert "an operator gets 403 and an admin may resume it" in resume_doc


def test_conf17_the_guide_and_the_skill_say_rollback_survives_an_mcp_revocation():
    guide = flat(GUIDE.read_text())
    assert "A revoked MCP server does not block a rollback" in guide
    skill = skill_recipe()
    # The recipe names every refused call, and the rollback rule.
    assert ("`harness_resume`, `harness_send_message` and `harness_fork` are refused"
            in skill)
    assert "`harness_rollback` is refused only for a revoked local folder or sandbox" in skill


# == same class: the guide's other promises ================================================


def test_config_yaml_changes_need_a_restart_and_the_guide_says_so():
    """The runtime keeps the HarnessSettings it was built with: nothing
    re-reads config.yaml. mcp_servers.json, by contrast, is read by the
    manager on every use. The guide used to say a local_roots change
    applies at the next message."""
    import ast

    import app.harness.runtime as runtime_module

    tree = ast.parse(Path(runtime_module.__file__).read_text())
    # Only __init__ sets self.hs, and the runtime never loads settings.
    setters = [fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
               for node in ast.walk(fn) if isinstance(node, ast.Assign)
               for target in node.targets
               if isinstance(target, ast.Attribute) and target.attr == "hs"
               and isinstance(target.value, ast.Name) and target.value.id == "self"]
    assert setters == ["__init__"]
    names = ({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
             | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)})
    assert "load_settings" not in names
    old = flat("`enabled`, `operators` and `harness.local_roots` are policy, not a "
               "snapshot: a change applies to existing sessions at their next message, "
               "resume, fork or tool call")
    guide = flat(GUIDE.read_text())
    assert old not in guide
    assert "config.yaml is read when the backend starts" in guide
    assert "Edits to `mcp_servers.json`" in guide and "apply at once" in guide


def test_run_shell_git_asks_only_while_shell_mutating_is_gated_off_the_host():
    """The guide said the model's git commands never run without asking.
    git is never read_only, so on the host it always asks; in Docker and on
    a GPU box it asks only while shell_mutating is gated."""
    for command in ("git status", "git log", "git diff"):
        assert classify(command).level == "mutating", command
    ungated = frozenset({"shell_destructive"})
    for sandbox in ("docker", "remote"):
        assert required_class("run_shell", risk_level="mutating", sandbox=sandbox,
                              gated=ungated, checkpoints_available=True) is None
        assert required_class("run_shell", risk_level="mutating", sandbox=sandbox,
                              gated=frozenset({"shell_mutating"}),
                              checkpoints_available=True) == "shell_mutating"
    assert required_class("run_shell", risk_level="mutating", sandbox="host",
                          gated=frozenset(), checkpoints_available=True) == "shell_mutating"
    guide = flat(GUIDE.read_text())
    assert "The model's own git commands never run without asking." not in guide
    assert "while `shell_mutating` is gated" in guide


def test_the_guide_does_not_promise_that_resume_always_continues():
    guide = flat(GUIDE.read_text())
    assert "stopped on purpose; `status_reason` says why. `resume` continues |" not in guide
    assert "`context_exhausted`" in guide and "pauses again" in guide
    wait_doc = doc_of(mcp_server.harness_wait_events)
    assert "context_exhausted, which harness_resume continues" not in wait_doc


async def test_a_session_keeps_the_gated_classes_it_was_created_with(tmp_path, runtimes):
    """The guide says a session keeps its gated set for its life: the tools
    read the session row, never the current harness.gated_classes."""
    runtime = runtimes(tmp_path, ScriptedModel(), gated_classes=("gpu_spend",))
    view = await runtime.create_session(
        {"model": "scripted", "gated_classes": ["file_write"]}, **ADMIN)
    runtime.hs = dataclasses.replace(runtime.hs, gated_classes=("shell_mutating",))
    row = runtime.db.get_harness_session(view["id"])
    assert row["gated_classes"] == ["gpu_spend", "file_write"]
    assert "The session keeps the resulting set for its life" in flat(GUIDE.read_text())


def test_the_example_config_and_the_guides_example_are_valid_configs():
    """Both examples are documentation: every field in them must be one the
    loader accepts, so a copy only needs its ${VAR}s set."""
    import re

    from app.harness.mcp_client import load_mcp_config

    example = Path(__file__).resolve().parents[2] / "mcp_servers.example.json"
    block = re.search(r"```json\n(.*?)```", GUIDE.read_text(), re.S).group(1)
    for source in (example.read_text(), block):
        names = set(re.findall(r"\$\{([A-Z_]+)\}", source))
        environ = {name: "x" * 12 for name in names}
        config = load_mcp_config(source, environ)
        assert config.config_error is None
        assert config.servers
        for server in config.servers:
            assert server.valid, (server.name, server.error)
