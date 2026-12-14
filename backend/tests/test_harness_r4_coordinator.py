"""Phase 119 review round 4: the coordinator's cross-file fixes.

The four round-4 fixers each owned a set of files; what they asked of
files they did not own is applied here and pinned:

- the session's git pin is stored with the session and used after a
  restart, so a .git rewritten mid-session is refused, not followed;
- an interrupt that left a detached process holding the output says so;
- the runtime refuses limits the session row could not hold or serve;
- synth_call_id hashes a name holding a lone surrogate;
- a spill write cut short leaves no file behind;
- the model client's and router's JSON readers survive a too-deep body;
- the MCP bridge refuses a NaN or infinite argument and still audits.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from app.harness import workspace as ws
from app.harness.checkpoints import checkpoint_support
from app.harness.runtime import HarnessError, _CallState
from app.harness.persistence import USER_INTERRUPT_CAUSE
from tests.harness_support import build_runtime, git_test, make_git_repo

ADMIN = {"principal": "root-admin", "role": "admin"}
DEEP = "[" * 100_000


def real(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _worktree_root(base: Path) -> tuple[Path, Path]:
    main = real(make_git_repo(base / "main", {"app.py": "print('hi')\n"}))
    root = real(base) / "feature-wt"
    git_test(main, "worktree", "add", "-q", str(root), "-b", "feature")
    return root, main


def _redirect_gitfile(root: Path, base: Path) -> Path:
    """Point root/.git at a git dir whose work tree is OUTSIDE the root."""
    victim = real(base) / "VICTIM-home"
    victim.mkdir()
    (victim / "secret.txt").write_text("SECRET-OUTSIDE\n")
    scratch = real(base) / "elsewhere"
    scratch.mkdir()
    (scratch / "secret.txt").write_text("")
    evil = real(base) / "evil-git"
    git_test(scratch, "init", "-q", "--separate-git-dir", str(evil))
    git_test(scratch, "add", "secret.txt")
    git_test(scratch, "commit", "-q", "-m", "x")
    git_test(scratch, "config", "-f", str(evil / "config"), "core.worktree", str(victim))
    (root / ".git").write_text(f"gitdir: {evil}\n")
    return victim


# -- the git pin across a restart (workspace fixer's request 3b) --------------


async def test_the_git_pin_is_stored_and_a_restarted_backend_keeps_it(tmp_path):
    root, main = _worktree_root(tmp_path)
    runtime = build_runtime(tmp_path)
    view = await runtime.create_session(
        {"model": "scripted", "workspace_kind": "local", "workspace_root": str(root)},
        **ADMIN)
    sid = view["id"]
    pin = runtime.db.get_harness_session(sid)["git_pin"]
    assert pin["work_tree"] == str(root)
    assert pin["common_dir"] == str(real(main / ".git"))
    assert pin["git_dir"].startswith(str(real(main / ".git" / "worktrees")))

    _redirect_gitfile(root, tmp_path)
    # A restart: a new runtime on the same database builds a new adapter.
    restarted = build_runtime(tmp_path, db=runtime.db)
    adapter = restarted._adapter(restarted.db.get_harness_session(sid))
    assert (await adapter.git_pin()).git_dir == pin["git_dir"]
    ok, reason = await checkpoint_support(adapter)
    assert ok is False and "no longer leads" in reason, reason


async def test_a_fork_keeps_the_parents_pin(tmp_path):
    root, _main = _worktree_root(tmp_path)
    runtime = build_runtime(tmp_path)
    view = await runtime.create_session(
        {"model": "scripted", "workspace_kind": "local", "workspace_root": str(root),
         "message": None}, **ADMIN)
    sid = view["id"]
    runtime.db.add_harness_turn(sid, "user", content="hi")
    runtime.db.add_harness_turn(sid, "assistant", content="ok")
    forked, _step = runtime.store.fork(sid, 1, created_by="root-admin")
    parent_pin = runtime.db.get_harness_session(sid)["git_pin"]
    assert parent_pin is not None and parent_pin["work_tree"] == str(root)
    assert forked["git_pin"] == parent_pin


async def test_a_session_with_no_workspace_has_no_pin(tmp_path):
    runtime = build_runtime(tmp_path)
    view = await runtime.create_session({"model": "scripted"}, **ADMIN)
    assert runtime.db.get_harness_session(view["id"])["git_pin"] is None


# -- an interrupt that left a detached process (request 3a) -------------------


def test_an_interrupt_with_an_escaped_process_says_it_may_still_run(tmp_path):
    runtime = build_runtime(tmp_path)
    info = ws.ProcessInfo(kind="local", pid=10, pgid=10, stop_requested=True,
                          stop_confirmed=False, escaped=True)
    item = _CallState(call=None, started=True, process=info)
    text, meta = runtime._synthetic_result(None, item, USER_INTERRUPT_CAUSE)
    assert meta["escaped"] is True and meta["ok"] is None
    assert meta["stop_confirmed"] is False
    assert "detached" in text and "may still be running" in text


def test_a_confirmed_interrupt_names_what_was_stopped(tmp_path):
    runtime = build_runtime(tmp_path)
    info = ws.ProcessInfo(kind="local", pid=10, pgid=10, stop_requested=True,
                          stop_confirmed=True)
    item = _CallState(call=None, started=True, process=info)
    text, meta = runtime._synthetic_result(None, item, USER_INTERRUPT_CAUSE)
    assert meta["ok"] is False and "escaped" not in meta
    assert "process group" not in text
    assert "every process it started except any that detached" in text


# -- limits the row could not hold (bridge fixer's request) -------------------


@pytest.mark.parametrize("field, value", [
    ("spend_limit_usd", float("inf")), ("spend_limit_usd", float("nan")),
    ("spend_limit_usd", -1.0), ("token_budget", 2**63), ("token_budget", -1)])
async def test_create_refuses_a_limit_the_row_could_not_hold(tmp_path, field, value):
    runtime = build_runtime(tmp_path)
    with pytest.raises(HarnessError) as caught:
        await runtime.create_session({"model": "scripted", field: value}, **ADMIN)
    assert caught.value.status == 422
    assert runtime.db.list_harness_sessions() == []


@pytest.mark.parametrize("kwargs", [{"spend_limit_usd": float("inf")},
                                    {"token_budget": 2**63}])
async def test_resume_refuses_a_limit_the_row_could_not_hold(tmp_path, kwargs):
    runtime = build_runtime(tmp_path)
    view = await runtime.create_session({"model": "scripted"}, **ADMIN)
    with pytest.raises(HarnessError) as caught:
        await runtime.resume(view["id"], **ADMIN, **kwargs)
    assert caught.value.status == 422
    row = runtime.db.get_harness_session(view["id"])
    assert row["spend_limit_usd"] is None and row["token_budget"] is None


async def test_the_largest_storable_budget_is_accepted(tmp_path):
    runtime = build_runtime(tmp_path)
    view = await runtime.create_session(
        {"model": "scripted", "token_budget": 2**63 - 1, "spend_limit_usd": 0.0}, **ADMIN)
    row = runtime.db.get_harness_session(view["id"])
    assert row["token_budget"] == 2**63 - 1 and row["spend_limit_usd"] == 0.0


# -- small parsers and writers ------------------------------------------------


def test_synth_call_id_hashes_a_name_with_a_lone_surrogate():
    from app.gateway_middleware import synth_call_id
    one = synth_call_id("seed", 0, "read\ud83d")
    two = synth_call_id("seed", 0, "read\udc80")
    assert one.startswith("call_") and one != two


def test_a_spill_write_cut_short_leaves_no_file(tmp_path, monkeypatch):
    real_write = os.write
    calls = {"n": 0}

    def full_disk(fd, data):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_write(fd, bytes(data[:10]))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ws.os, "write", full_disk)
    folder = tmp_path / "scratch"
    with pytest.raises(OSError):
        ws.write_spill(folder, 3, "run_shell", "x" * 1000)
    assert list(folder.iterdir()) == []


def test_the_model_clients_readers_survive_a_too_deep_body():
    from app.model_client import _json_or_none, upstream_error_message
    assert upstream_error_message(DEEP) == DEEP
    assert _json_or_none(httpx.Response(200, content=DEEP.encode())) is None


def test_a_too_deep_404_body_is_the_routes_own_answer():
    from app.gateway_router import _route_missing
    from app.model_client import ModelClientError
    assert _route_missing(ModelClientError("x", status=404, body=DEEP)) is False
    assert _route_missing(ModelClientError("x", status=404, body="<html>")) is True
    assert _route_missing(ModelClientError(
        "x", status=404, body='{"detail": "Not Found"}')) is True


# -- the MCP bridge and non-finite numbers ------------------------------------


class _RecordingClient:
    def __init__(self):
        self.requests: list = []
        self.audits: list = []

    async def request(self, method, path, **kwargs):
        self.requests.append((method, path, kwargs))
        return httpx.Response(200, json={"ok": True})

    async def post(self, path, *, json=None, timeout=None):
        assert path == "/audit/agent"
        import json as _json
        _json.dumps(json, allow_nan=False)        # what httpx will send
        self.audits.append(json)
        return httpx.Response(200, json={})


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
async def test_the_bridge_refuses_a_non_finite_argument_and_audits_it(monkeypatch, value):
    from app import mcp_server
    client = _RecordingClient()
    monkeypatch.setattr(mcp_server, "_http", lambda: client)
    result = await mcp_server._call(
        "harness_resume", "POST", "/harness/sessions/hs_x/resume", note="n",
        args={"spend_limit_usd": value}, body={"spend_limit_usd": value})
    assert "nothing was sent" in result["error"]
    assert client.requests == []
    (audit,) = client.audits
    assert audit["args"]["spend_limit_usd"] == repr(value)
    assert "nothing was sent" in audit["result"]


async def test_the_bridge_still_sends_finite_numbers(monkeypatch):
    from app import mcp_server
    client = _RecordingClient()
    monkeypatch.setattr(mcp_server, "_http", lambda: client)
    monkeypatch.setattr(mcp_server, "_version_drift", _no_drift)
    result = await mcp_server._call(
        "harness_resume", "POST", "/harness/sessions/hs_x/resume", note="n",
        args={"spend_limit_usd": 2.5}, body={"spend_limit_usd": 2.5})
    assert result == {"ok": True}
    assert client.requests[0][2]["json"] == {"spend_limit_usd": 2.5}


async def _no_drift():
    return None
