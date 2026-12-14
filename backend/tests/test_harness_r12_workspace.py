"""Phase 119 review round 12: the workspace fix.

conf5  GPU box: the model's command runs in a LOGIN shell, so the box's
       ~/.bash_profile runs first. A profile that never hands control back
       (`exec zsh`, `exec /bin/sh`, `exit`, or one that never finishes)
       means the command never runs, yet the wrapper reported the
       profile's exit status as the command's: "exit 0" for an approved
       `rm`, "PASSED" for a test suite that never ran. The script now marks
       its start on the line right after the profile, and a missing mark
       means no exit code is reported.

Round 14 (contested0, owner decision): a mark still set does not prove
the command never ran (one that writes into its own mark looks the
same), so these tests now assert "whether the command ran is not known"
(ExecResult.start_unseen; ok, started and passed null) where they used to
assert "did not run" (ok false, started false), and that an interrupt
during the profile no longer claims "never started".

Class: an exit code reported for a command whose start was never observed.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import os
import shlex

import pytest

from app.harness import workspace as ws
from app.harness.tools import shell as shell_tools
from app.harness.workspace import ProcessInfo, SshExecutor
from tests.harness_support import (
    LocalBashConnection,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)
from tests.test_harness_r2_workspace import remote_adapter
from tests.test_harness_r5_workspace import REMOTE_REGISTRY, real

SID = "hs_r12ws"

# Profiles that never hand control back to the login shell. `exec` of
# another shell: it gets no -c script, reads its (empty) stdin and exits 0.
NEVER_RETURNS = [
    "exec /bin/sh\n",
    "exec /bin/sh -i\n",
    "exit 0\n",
    "exit 1\n",
]


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _box(tmp_path, profile: str | None):
    """(root, adapter, conn, marker): a GPU-box workspace whose login
    profile is `profile` (None: no profile at all), and the path of a file
    only the command creates."""
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    if profile is not None:
        (conn.home / ".bash_profile").write_text(profile)
    marker = tmp_path / "COMMAND-RAN"
    return root, adapter, conn, marker


def _leftover_files(conn) -> list[str]:
    """Anything the wrapper left in its pidfile folder (it cleans up)."""
    base = conn.home / ".manifold"
    return sorted(p.name for p in base.rglob("*") if p.is_file()) if base.exists() else []


# == the executor: a missing start mark reports no exit code ==================================


@pytest.mark.parametrize("profile", NEVER_RETURNS)
async def test_a_profile_that_never_hands_control_back_reports_no_exit_code(tmp_path,
                                                                            profile):
    _, adapter, conn, marker = _box(tmp_path, profile)
    # `exit 0`: before the fix the run reported the profile's status as
    # the command's, so this would read as a success.
    result = await adapter.shell(f"touch {shlex.quote(str(marker))} && echo ran; exit 0",
                                 timeout=20)
    assert not marker.exists(), "the command ran after all"
    assert result.start_unseen is not None and result.start_unseen.startswith(
        "whether the command ran is not known"), \
        (result.exit_code, result.stdout, result.stderr)
    assert result.exit_code is None          # the profile's status is not the command's
    assert result.ok is False
    assert "ran" not in result.stdout
    assert _leftover_files(conn) == []


async def test_a_profile_that_never_finishes_reports_no_exit_code_and_timed_out(tmp_path):
    _, adapter, conn, marker = _box(tmp_path, "while :; do sleep 0.1; done\n")
    result = await adapter.shell(f"touch {shlex.quote(str(marker))}", timeout=2)
    assert not marker.exists()
    assert result.timed_out is True          # the clock says so
    assert result.start_unseen is not None, (result.exit_code, result.stderr)
    assert result.exit_code is None and result.ok is False
    assert _leftover_files(conn) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
async def test_a_start_mark_that_cannot_be_written_refuses_and_says_so(tmp_path):
    """The profile makes the start mark unwritable: the line after it must
    refuse (nothing runs) rather than run a command it cannot report."""
    profile = 'chmod 000 "$HOME"/.manifold/harness/*/*.start 2>/dev/null\n'
    _, adapter, conn, marker = _box(tmp_path, profile)
    result = await adapter.shell(f"touch {shlex.quote(str(marker))}", timeout=20)
    assert not marker.exists(), "the command ran without its start being recorded"
    assert result.start_unseen is not None, (result.exit_code, result.stderr)
    assert "nothing was run" in result.stderr, result.stderr
    assert _leftover_files(conn) == []


async def test_the_buffered_fallback_also_reports_no_exit_code(tmp_path):
    _, adapter, conn, marker = _box(tmp_path, "exit 0\n")
    conn.create_process = None               # forces SshExecutor._run_buffered
    result = await adapter.shell(f"touch {shlex.quote(str(marker))}", timeout=20)
    assert not marker.exists()
    assert result.start_unseen is not None, (result.exit_code, result.stderr)
    assert result.exit_code is None and result.ok is False


async def test_an_interrupt_while_the_profile_runs_claims_nothing_about_the_start(tmp_path):
    """Round 14: the start mark still set does not prove the command never
    started (it may have rewritten the mark), so never_started stays False
    and run_shell words the interrupt generically ("it may have partly
    run"). Round 12 asserted never_started True here."""
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    conn = LocalBashConnection(tmp_path / "remote-side")
    running = tmp_path / "PROFILE-RUNNING"
    (conn.home / ".bash_profile").write_text(
        f"touch {shlex.quote(str(running))}; sleep 30\n")
    executor = SshExecutor(lambda: conn, instance_id="i-r12", session_id=SID,
                           kill_grace_seconds=0.3)
    infos: list[ProcessInfo] = []
    marker = tmp_path / "COMMAND-RAN"
    task = asyncio.create_task(executor.run(f"touch {shlex.quote(str(marker))}",
                                            cwd=str(root), timeout=60,
                                            on_start=infos.append))
    for _ in range(200):
        if running.exists():
            break
        await asyncio.sleep(0.05)
    assert running.exists(), "the profile never started"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    info = infos[0]
    assert info.stop_confirmed is True
    assert info.never_started is False       # not known, so not claimed
    assert info.exit_code_before_stop is None  # the profile's status is not kept
    assert shell_tools.interrupted_note("remote", info) is None
    assert not marker.exists()


# == ordinary profiles and commands are unchanged ===========================================


@pytest.mark.parametrize("profile", [None, "echo welcome\n", "cd \"$HOME\"\n"])
async def test_an_ordinary_profile_still_reports_the_command_own_exit_code(tmp_path,
                                                                           profile):
    _, adapter, conn, marker = _box(tmp_path, profile)
    result = await adapter.shell(f"touch {shlex.quote(str(marker))}; echo ran; exit 3",
                                 timeout=20)
    assert marker.exists()
    assert result.start_unseen is None
    assert result.exit_code == 3
    assert result.stdout.endswith("ran\n"), result.stdout
    assert _leftover_files(conn) == []
    ok = await adapter.shell("true", timeout=20)
    assert ok.ok is True and ok.exit_code == 0 and ok.start_unseen is None


async def test_a_command_that_deletes_the_harness_folder_is_still_said_to_have_run(tmp_path):
    """The start mark is "an empty file means not started": a command that
    removes the whole folder (`rm -rf ~/.manifold`) ran, and is reported
    with its own exit code, never as "not known"."""
    _, adapter, _, marker = _box(tmp_path, "echo welcome\n")
    result = await adapter.shell(
        f'rm -rf "$HOME/.manifold"; touch {shlex.quote(str(marker))}; exit 0', timeout=20)
    assert marker.exists()
    assert result.start_unseen is None, result.start_unseen
    assert result.exit_code == 0 and result.ok is True


async def test_manifold_own_argv_commands_are_unaffected_by_the_profile(tmp_path):
    """Manifold's own commands (git plumbing, file ops) run without a login
    shell: no start mark is expected, and the profile never runs."""
    root, adapter, conn, _ = _box(tmp_path, "exit 0\n")
    result = await adapter.git(["rev-parse", "--is-inside-work-tree"], acting=False)
    assert result.exit_code == 0 and result.stdout.strip() == "true", result.stderr
    assert result.start_unseen is None
    text, _, _ = await adapter.read_text("README.md", max_bytes=1000)
    assert text == "hello\n"
    assert _leftover_files(conn) == []


# == the tools: run_shell and verify_workspace say "not known" ==============================


async def _execute(adapter, tmp_path, name, command):
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    prepared = await REMOTE_REGISTRY.prepare(tool_call(name, {"command": command}), ctx)
    assert prepared.error is None, prepared.error
    return await REMOTE_REGISTRY.execute(prepared, ctx), recorder


@pytest.mark.parametrize("profile", ["exec /bin/sh\n", "exit 0\n"])
async def test_run_shell_says_whether_it_ran_is_not_known(tmp_path, profile):
    root, adapter, _, _ = _box(tmp_path, profile)
    output, recorder = await _execute(adapter, tmp_path, "run_shell",
                                      "rm README.md && echo removed")
    assert (root / "README.md").exists()
    assert output.ok is None, output.text            # unknown, never "failed"
    assert output.text.startswith("whether the command ran is not known"), output.text
    assert "exit 0" not in output.text
    assert output.data["exit_code"] is None
    assert output.data["started"] is None
    row = recorder.audit_rows("harness_shell")[-1]
    assert row["started"] is None and row["exit_code"] is None, row
    assert row["ok"] is None, row


@pytest.mark.parametrize("profile", ["exec /bin/sh\n", "exit 0\n"])
async def test_verify_workspace_gives_no_verdict_never_passed(tmp_path, profile):
    root, adapter, _, _ = _box(tmp_path, profile)
    (root / "test_x.py").write_text("def test_x():\n    assert False\n")
    output, _ = await _execute(adapter, tmp_path, "verify_workspace",
                               "python3 -m pytest -q")
    assert output.ok is None, output.text
    assert output.text.startswith("NO VERDICT ("), output.text
    assert "PASSED" not in output.text and "NOT RUN" not in output.text
    assert output.data["passed"] is None
    assert output.data["started"] is None
    assert output.data["framework"] is None
    assert output.data["counts"] == {"passed": None, "failed": None, "errors": None,
                                     "skipped": None}


async def test_run_shell_with_an_ordinary_profile_is_unchanged(tmp_path):
    _, adapter, _, _ = _box(tmp_path, "echo welcome\n")
    output, recorder = await _execute(adapter, tmp_path, "run_shell", "echo hi; exit 4")
    assert output.ok is False
    assert output.text.startswith("exit 4\n"), output.text
    assert "started" not in output.data
    assert "started" not in recorder.audit_rows("harness_shell")[-1]


# == the end line format keeps its rules ====================================================


def test_the_end_line_accepts_the_not_run_statuses_only_with_the_nonce():
    nonce = "ab" * 16
    for status, leftover in (("notrun-none", None), ("notrun-stopped", True),
                             ("notrun-alive", False)):
        raw = f"x\n{nonce}:{status}:0\n".encode()
        assert ws._take_leftover_report(raw, nonce) == (b"x\n", leftover, 0, True)
        assert ws._end_says_start_unseen(raw, nonce) is True
    for raw in (f"{nonce}:none:0\n", f"{nonce}:cancelled:125\n", "notrun-none:0\n",
                f"{'cd' * 16}:notrun-none:0\n", f"{nonce}:notrun-cancelled:0\n"):
        assert ws._end_says_start_unseen(raw.encode(), nonce) is False, raw
    # The buffered fallback trusts it only as the exact last line.
    late = f"{nonce}:notrun-none:0\nlate\n".encode()
    assert ws._end_says_start_unseen(late, nonce, at_end_only=True) is False
