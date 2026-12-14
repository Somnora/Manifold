"""Phase 119, review round 14: regression tests for the "core" findings.

- confirmed[1]: in a Docker session every exit 127 became "'<first word>'
  is not available in sandbox image", and the command's output was
  dropped. A program that ran and exited 127 itself (`python3 -c
  'sys.exit(127)'`), or a script whose INNER program was missing, was
  reported as a missing first word. The sentence is now said only when
  the shell's own "not found" line names the program, and the output is
  always kept after it.
- confirmed[2]: the refusal for a frozen MCP tool on a cut listing said
  "The next run lists the server again", but a server's tool list is read
  once per connection, so the next run read the same cut list. The text
  now says when the list is really read again. Same class, swept: the
  other restart refusals described that connect-time list as the
  server's current one ("now lists", "still lists", "no longer lists").
- contested[0] (owner decision): a GPU-box command that ran can refill
  its own start mark, so a start mark still set at the end does not
  prove the command never ran. The gating stays (no exit code is
  reported, since it may be the login profile's), but every sentence and
  field now says only what is known: Manifold saw no record that the
  command started, so whether it ran is not known.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection (local bash against a temp dir), Docker is
FakeDockerExecutor fed the exact output real bash gives, MCP servers are
in memory.
"""

from __future__ import annotations

import asyncio
import shlex
import subprocess

import pytest

from app.harness import workspace as ws
from app.harness.tools import shell
from app.harness.workspace import ExecResult, ProcessInfo, SshExecutor
from tests.harness_support import (
    LocalBashConnection,
    isolate_home,
    make_git_repo,
)
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    runtimes,
    tool_turns,
)
from tests.test_harness_r12_core import call_frozen, mcp_session, relist
from tests.test_harness_r12_workspace import SID, _box, _execute, real
from tests.test_harness_r13_core import paged_session, repage
from tests.test_harness_tools import docker, run_tool, store  # noqa: F401  (fixtures)

IMAGE = "python:3.12-slim"
MISSING = "is not available in sandbox image"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _bash(script: str, cwd) -> ExecResult:
    """What real bash gives for `script` (the fake Docker executor is fed it)."""
    done = subprocess.run(["/bin/bash", "-c", script], cwd=cwd, capture_output=True,
                          text=True, timeout=20)
    return ExecResult(done.returncode, done.stdout, done.stderr)


# == confirmed[1]: Docker exit 127 ==========================================================


async def test_conf1_a_program_that_exits_127_itself_is_not_called_missing(docker):
    command = "python3 -c 'import sys; print(42); sys.exit(127)'"
    docker.executor.result = _bash(command, docker.root)
    assert docker.executor.result.exit_code == 127
    _, out = await run_tool(docker.ctx, "run_shell", {"command": command})
    assert MISSING not in out.text, out.text
    assert out.text == "exit 127\n42", out.text
    assert out.ok is False and out.data["exit_code"] == 127


async def test_conf1_verify_keeps_the_verdict_and_counts_of_an_exit_127(docker):
    docker.executor.result = ExecResult(127, "3 passed in 0.10s\n", "")
    _, out = await run_tool(docker.ctx, "verify_workspace", {"command": "pytest -q"})
    assert MISSING not in out.text, out.text
    assert out.text.startswith("FAILED (exit 127); pytest: 3 passed"), out.text
    assert out.data["counts"]["passed"] == 3 and out.data["framework"] == "pytest"
    assert out.data["passed"] is False


async def test_conf1_a_script_whose_inner_program_is_missing_names_that_program(docker):
    (docker.root / "t.sh").write_text("echo start\nnosuchprog-xyz\n")
    (docker.root / "t.sh").chmod(0o755)
    docker.executor.result = _bash("./t.sh", docker.root)
    assert "nosuchprog-xyz: command not found" in docker.executor.result.stderr
    _, out = await run_tool(docker.ctx, "run_shell", {"command": "./t.sh"})
    first, rest = out.text.split("\n", 1)
    assert first == (f"Error: 'nosuchprog-xyz' {MISSING} {IMAGE}; "
                     "set harness.sandbox_image"), out.text
    # The output is kept after the sentence, not dropped.
    assert rest.startswith("exit 127\nstart\n[stderr]\n"), out.text
    assert "nosuchprog-xyz: command not found" in rest
    assert out.ok is False


@pytest.mark.parametrize("stderr, name", [
    ("bash: line 1: uv: command not found\n", "uv"),
    ("/bin/bash: nosuchprog-xyz: command not found\n", "nosuchprog-xyz"),
    ("sh: 1: jest: not found\n", "jest"),               # dash, the image's /bin/sh
])
async def test_conf1_a_shell_not_found_line_names_its_program(docker, stderr, name):
    docker.executor.result = ExecResult(127, "", stderr)
    _, out = await run_tool(docker.ctx, "run_shell", {"command": "npm test"})
    assert out.text.split("\n", 1)[0] == (
        f"Error: '{name}' {MISSING} {IMAGE}; set harness.sandbox_image"), out.text
    assert out.text.split("\n", 1)[1].startswith("exit 127\n[stderr]\n"), out.text


def test_conf1_no_not_found_line_names_nothing():
    for stderr in ("", "boom\n", "foo:bar: command not found\n"):
        assert ws.docker_missing_command_text(IMAGE, stderr) is None, stderr


# == confirmed[2]: a cut listing is read again only on a reconnect =========================


async def test_conf2_the_cut_listing_refusal_says_when_the_list_is_read_again(
        tmp_path, runtimes):
    """No connectors.drop() between the cut listing and the next runs: the
    connection stays up, so the list is NOT read again, and the text must
    not promise that it is."""
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs.read"], ["other"], ["more"]],
                     repeat=True)
        runtime._mcp_specs.pop(sid)              # what a restart forgets
        await call_frozen(runtime, model, sid)
        state["repeat"] = False                  # the server pages correctly now
        await call_frozen(runtime, model, sid)
        text = tool_turns(runtime, sid)[-1]["content"]
        assert state["ran"] == []
        assert "tool list was cut" in text, text
        assert "The next run lists the server again" not in text, text
        assert "read again only when Manifold reconnects to srv" in text, text
    finally:
        await manager.close()


async def test_conf2_restart_refusals_say_the_list_is_the_connect_time_one(
        tmp_path, runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read"])
    try:
        await relist(manager, connectors, state, [("other", "x")])
        runtime._mcp_specs.pop(sid)
        await call_frozen(runtime, model, sid)
        text = tool_turns(runtime, sid)[-1]["content"]
        assert "no longer lists" not in text, text
        assert "as read when Manifold connected to it" in text, text
        assert "does not have this tool" in text, text
    finally:
        await manager.close()


# == contested[0]: a start mark still set means "not known", never "did not run" ===========

REFILL = 'for f in "$HOME"/.manifold/harness/*/*.start; do printf x > "$f"; done'


async def test_cont0_a_command_that_refills_its_start_mark_is_not_said_to_have_not_run(
        tmp_path):
    root, adapter, _, _ = _box(tmp_path, "export FOO=1\n")
    output, recorder = await _execute(adapter, tmp_path, "run_shell",
                                      f"rm README.md && echo removed; {REFILL}")
    assert not (root / "README.md").exists()          # it ran
    assert not output.text.startswith("did not run"), output.text
    assert "whether the command ran is not known" in output.text, output.text
    assert "removed" in output.text                   # its output is still shown
    assert output.ok is None                          # outcome unknown, not "failed"
    assert output.data["exit_code"] is None
    assert output.data["started"] is None             # unknown, never False
    row = recorder.audit_rows("harness_shell")[-1]
    assert row["started"] is None and row["ok"] is None, row
    assert row["exit_code"] is None


async def test_cont0_verify_says_no_verdict_not_not_run(tmp_path):
    root, adapter, _, _ = _box(tmp_path, "export FOO=1\n")
    output, recorder = await _execute(adapter, tmp_path, "verify_workspace",
                                      f"{REFILL}; echo '3 passed in 0.1s'")
    assert "NOT RUN" not in output.text, output.text
    assert output.text.startswith("NO VERDICT ("), output.text
    assert "whether the command ran is not known" in output.text, output.text
    assert output.ok is None
    assert output.data["passed"] is None and output.data["started"] is None
    # The output's origin is not known, so no count is read out of it.
    assert output.data["framework"] is None
    assert set(output.data["counts"].values()) == {None}
    assert "3 passed" in output.text                  # but it is shown


async def test_cont0_an_interrupt_after_a_refill_is_not_called_never_started(tmp_path):
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r14", session_id=SID,
                           kill_grace_seconds=0.3)
    infos: list[ProcessInfo] = []
    marker = tmp_path / "COMMAND-RAN"
    command = f"touch {shlex.quote(str(marker))}; {REFILL}; sleep 30"
    task = asyncio.create_task(executor.run(command, cwd=str(root), timeout=60,
                                            on_start=infos.append))
    for _ in range(200):
        if marker.exists():
            break
        await asyncio.sleep(0.05)
    assert marker.exists(), "the command never started"
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    info = infos[0]
    assert info.never_started is False, "a command that ran was called never started"
    assert info.exit_code_before_stop is None        # the status is not the command's
    # run_shell then words it generically ("it may have partly run").
    assert shell.interrupted_note("remote", info) is None


async def test_cont0_a_profile_that_never_returns_still_reports_no_exit_code(tmp_path):
    """The round-12 gating is kept: the profile's status is never reported
    as the command's."""
    root, adapter, _, _ = _box(tmp_path, "exit 0\n")
    output, _ = await _execute(adapter, tmp_path, "run_shell", "rm README.md && echo removed")
    assert (root / "README.md").exists()
    assert "exit 0" not in output.text
    assert output.text.startswith("whether the command ran is not known"), output.text
    assert output.data["exit_code"] is None and output.ok is None


@pytest.mark.parametrize("fields", [
    {"leftover_stopped": True},
    {"leftover_stopped": False},
    {"escaped": True},
])
def test_cont0_leftover_notes_blame_no_one_when_the_start_is_unseen(fields):
    result = ExecResult(None, "", "", start_unseen="whether ...", **fields)
    note = shell._leftover_note(result)
    assert note.startswith("\n[")
    assert "the command left" not in note and "the command started" not in note, note
    assert "login shell started" not in note, note
