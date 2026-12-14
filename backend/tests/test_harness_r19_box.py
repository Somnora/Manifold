"""Phase 119 review round 19: the GPU-box ("box") fixer's findings.

conf4  A login profile that makes CDPATH read-only (`readonly CDPATH=/x`)
       survives the `unset` on the line after the profile: bash refuses to
       unset a read-only variable, says so on stderr and carries on. The
       jail judged `cd etc` as a folder inside the workspace, but bash's cd
       followed the surviving CDPATH out of it, so a read-only
       `cd etc && cat secret.txt` read a file outside the workspace without
       asking. With `set -e` in the profile as well, the failed unset ended
       the shell after the start mark was emptied, and a command that never
       ran was reported as `exit 1`. Class: a step on the line after the
       profile whose failure nobody checks. The line now refuses (exit 125
       with a stderr line, nothing run) when the profile made any variable
       that the lines after it set or unset read-only.

conf5  A GPU box's login profile may leave background processes in the
       command's session (`sleep 30 &`). They are stopped when the command
       ends, and the notes said "the command left [them] running" although
       the command never started them. Class: model-facing text that names
       an owner Manifold cannot know. Outside the host sandbox, the notes
       now name both possible owners and say which is not known.

conf6  The idle reaper could not see a running remote harness command or
       a session waiting on an approval for that box, so it could reap the
       box mid-command and call it idle. The dispatcher now asks the
       harness (Dispatcher.harness_in_use, wired by the app to the
       runtime) at every idle verdict, and never reaps a box the harness
       says it is using, or one where it could not tell.

Nothing here opens SSH, runs Docker or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import re

import pytest

from app.harness import workspace as ws
from app.harness.tools import shell
from app.harness.workspace import ExecResult
from tests.harness_support import (isolate_home, make_git_repo, make_tool_context, tool_call,
                                   tool_session)
from tests.test_harness_r2_workspace import remote_adapter
from tests.test_harness_r5_workspace import REMOTE_REGISTRY, _shell, assert_free, real
from tests.test_idle_matrix import NOW, TIMEOUT, Harness

SID = "hs_r19box"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _box(tmp_path, profile: str):
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    (conn.home / ".bash_profile").write_text(profile)
    return root, adapter, conn


async def _run_tool(adapter, tmp_path, name, command):
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    if name == "run_shell":
        prepared = await _shell(REMOTE_REGISTRY, ctx, command)
    else:
        prepared = await REMOTE_REGISTRY.prepare(tool_call(name, {"command": command}), ctx)
        assert prepared.error is None, prepared.error
    return prepared, await REMOTE_REGISTRY.execute(prepared, ctx)


REFUSAL = "nothing was run"


# =============================================================================
# conf4: a variable the profile made read-only is refused, never run with
# =============================================================================


def _outside(tmp_path):
    outside = tmp_path / "outside"
    (outside / "etc").mkdir(parents=True)
    (outside / "etc" / "secret.txt").write_text("OUTSIDE_SECRET\n")
    return outside


@pytest.mark.parametrize("errexit", ["", "set -e\n"])
async def test_conf4_a_readonly_cdpath_cannot_move_a_free_read_out_of_the_workspace(
        tmp_path, errexit):
    outside = _outside(tmp_path)
    _, adapter, _ = _box(tmp_path, f"{errexit}readonly CDPATH={outside}\n")
    prepared, output = await _run_tool(adapter, tmp_path, "run_shell",
                                       "cd etc && cat secret.txt")
    assert_free(prepared)          # the jail judged `etc` as a folder in the workspace
    # Before the fix: OUTSIDE_SECRET was printed (no set -e), or a bare
    # `exit 1` was reported for a command that never ran (set -e).
    assert "OUTSIDE_SECRET" not in output.text, output.text
    assert output.text.startswith("exit 125\n"), output.text
    assert REFUSAL in output.text and "read-only" in output.text, output.text
    assert output.ok is False


async def test_conf4_the_command_does_not_run_when_a_variable_is_readonly(tmp_path):
    _, adapter, _ = _box(tmp_path, "set -e\nreadonly CDPATH=/\n")
    marker = tmp_path / "COMMAND-RAN"
    result = await adapter.shell(f"echo ran > {marker}", timeout=20)
    assert not marker.exists()
    assert result.exit_code == ws.CWD_LOST_EXIT, (result.exit_code, result.stderr)
    assert REFUSAL in result.stderr and "CDPATH" in result.stderr, result.stderr


@pytest.mark.parametrize("name", [n for n in ws.RESET_VARIABLES if n != "POSIXLY_CORRECT"])
async def test_conf4_every_variable_the_line_resets_is_checked(tmp_path, name):
    # Each keeps a harmless value, so only the read-only flag is under test
    # (PATH keeps the box's PATH so the profile itself still works).
    value = '"$PATH"' if name == "PATH" else "/usr/lib" if name == "LD_LIBRARY_PATH" \
        else "C" if name.startswith("LC_") or name == "LANG" else "x"
    _, adapter, _ = _box(tmp_path, f"readonly {name}={value}\n")
    marker = tmp_path / "COMMAND-RAN"
    result = await adapter.shell(f"echo ran > {marker}", timeout=20)
    assert not marker.exists(), name
    assert result.exit_code == ws.CWD_LOST_EXIT, (name, result.exit_code, result.stderr)
    assert REFUSAL in result.stderr, result.stderr


async def test_conf4_a_readonly_posixly_correct_is_refused_or_gone(tmp_path):
    """The option reset's `set +o posix` removes POSIXLY_CORRECT itself,
    read-only or not, in bash 3.2 (then the check finds nothing read-only
    and the command runs without it). Either outcome is safe; running WITH
    it is not."""
    _, adapter, _ = _box(tmp_path, "readonly POSIXLY_CORRECT=x\n")
    result = await adapter.shell('echo "[${POSIXLY_CORRECT+set}]"', timeout=20)
    if result.exit_code == ws.CWD_LOST_EXIT:
        assert REFUSAL in result.stderr and result.stdout == "", result
    else:
        assert result.exit_code == 0 and result.stdout == "[]\n", result


def _names_written(text: str) -> set[str]:
    """Every shell variable `text` assigns, unsets, exports or loops over."""
    names = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)=", text))
    names |= set(re.findall(r"\bfor ([A-Za-z_][A-Za-z0-9_]*) in\b", text))
    for args in re.findall(r"\bunset ([A-Za-z0-9_ ]+)", text):
        names |= set(args.split())
    return names


def test_conf4_the_checked_list_covers_every_variable_lines_one_and_two_write():
    """Kept in step with the code: a variable added to the lines after the
    profile must be added to RESET_VARIABLES, or a profile that made it
    read-only could stop the line (or, with set -e, end the shell)."""
    first, second, _ = ws.without_injection("ls", cwd="/w").split("\n")
    after_check = first[len(ws.RESET_SHELL_OPTIONS):] + "\n" + second
    missing = _names_written(after_check) - set(ws.RESET_VARIABLES)
    assert missing == set(), missing


async def test_conf4_an_ordinary_profile_still_runs_the_command(tmp_path):
    root, adapter, _ = _box(tmp_path, "export CDPATH=/tmp\nexport GREETING=hi\n")
    result = await adapter.shell('printf "%s %s" "$GREETING" "$PWD"; ls', timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout == f"hi {root}README.md\n", result.stdout
    assert result.stderr == ""


# =============================================================================
# conf5: background processes the profile started are not blamed on the command
# =============================================================================


@pytest.mark.parametrize("name, command", [("run_shell", "ls"),
                                           ("verify_workspace", "true")])
async def test_conf5_the_profiles_background_job_is_not_blamed_on_the_command(
        tmp_path, name, command):
    _, adapter, _ = _box(tmp_path, "sleep 30 &\n")
    _, output = await _run_tool(adapter, tmp_path, name, command)
    # The job was stopped (that part is true) ...
    assert output.data["leftover_stopped"] is True, output.data
    # ... but the command may not have started it, and the note says so.
    # Before the fix: "[processes the command left running in the
    # background were stopped when it ended; ...]".
    assert "or the login profile started before it" in output.text, output.text
    assert "cannot tell which" in output.text, output.text


@pytest.mark.parametrize("fields", [
    {"leftover_stopped": True},
    {"leftover_stopped": False},
    {"escaped": True},
])
def test_conf5_outside_the_host_the_leftover_notes_name_both_possible_owners(fields):
    result = ExecResult(0, "", "", **fields)
    for sandbox in ("remote", "docker", None):
        note = (shell._leftover_note(result, sandbox) if sandbox
                else shell._leftover_note(result))
        assert "login profile" in note and "cannot tell which" in note, (sandbox, note)
    # The host has no login profile: the command is the only possible owner.
    host = shell._leftover_note(result, "host")
    assert "login profile" not in host and "the command" in host, host


@pytest.mark.parametrize("stop_confirmed, escaped", [(True, None), (False, None),
                                                     (True, True)])
def test_conf5_the_interrupted_sentence_names_both_possible_owners_on_a_box(
        stop_confirmed, escaped):
    info = ws.ProcessInfo(kind="remote", pidfile="x")
    info.ended_before_stop = True
    info.exit_code_before_stop = 0
    info.stop_confirmed = stop_confirmed
    info.escaped = escaped
    remote = shell.interrupted_note("remote", info)
    assert "it, or the login profile before it," in remote, remote
    host = shell.interrupted_note("host", info)
    assert "login profile" not in host, host


# =============================================================================
# conf6: the idle reaper asks the harness before it reaps a box
# =============================================================================


@pytest.fixture
def idle(tmp_path, db):
    return Harness(tmp_path, db)


async def test_conf6_a_box_the_harness_is_using_is_never_reaped(idle):
    idle.add_instance("i-busy")                     # quiet for longer than the window
    idle.dispatcher.harness_in_use = (
        lambda iid: "agent harness session hs_1 is running a command here"
        if iid == "i-busy" else None)
    await idle.dispatcher._check_idle()
    # Before the fix: terminated as idle mid-command.
    assert idle.terminated == []
    status = idle.dispatcher.activity_status("i-busy")
    assert status["state"] == "harness_running" and status["busy"] is True, status
    assert "hs_1" in status["reason"]
    # The quiet window restarts from now, as for other evidence of work.
    assert idle.dispatcher.last_activity["i-busy"] == NOW


async def test_conf6_the_answer_is_asked_at_every_decision(idle):
    using = {"i-1"}
    idle.dispatcher.harness_in_use = lambda iid: "busy" if iid in using else None
    idle.add_instance("i-1")
    await idle.dispatcher._check_idle()
    assert idle.terminated == []
    # The command ended; a full quiet window later the box is reaped as usual.
    using.clear()
    idle.dispatcher.last_activity["i-1"] = NOW - TIMEOUT - 60
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == ["i-1"]
    assert idle.terminated[0][1]["force"] is False      # still rescue-then-destroy


async def test_conf6_asked_again_right_before_terminating(idle):
    """The endpoint probe between the first question and the terminate call
    awaits; a session may start a command on the box meanwhile."""
    answers = iter([None, "agent harness session hs_2 started a command here"])
    idle.dispatcher.harness_in_use = lambda iid: next(answers)
    idle.add_instance("i-1")
    await idle.dispatcher._check_idle()
    assert idle.terminated == []
    assert idle.dispatcher.activity_status("i-1")["state"] == "harness_running"


async def test_conf6_a_box_the_harness_is_not_using_is_reaped_as_before(idle):
    idle.dispatcher.harness_in_use = lambda iid: "busy" if iid == "i-other" else None
    idle.add_instance("i-idle")
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == ["i-idle"]


async def test_conf6_when_the_harness_cannot_say_the_box_is_not_reaped(idle):
    def broken(_iid):
        raise RuntimeError("boom")
    idle.dispatcher.harness_in_use = broken
    idle.add_instance("i-1")
    before = idle.dispatcher.last_activity["i-1"]
    await idle.dispatcher._check_idle()
    assert idle.terminated == []
    status = idle.dispatcher.activity_status("i-1")
    assert status["state"] == "unknown" and status["busy"] is None, status
    # "Cannot tell" is not evidence of work: the clock is not restarted, so
    # the box is judged at once when the harness can answer again.
    assert idle.dispatcher.last_activity["i-1"] == before


async def test_conf6_a_kept_alive_box_the_harness_is_using_reads_busy(idle):
    idle.add_instance("i-1", keep_alive=True)
    idle.dispatcher.harness_in_use = lambda iid: "busy"
    await idle.dispatcher._check_idle()
    assert idle.terminated == []
    assert idle.dispatcher.activity_status("i-1")["busy"] is True


async def test_conf6_no_harness_wired_changes_nothing(idle):
    assert idle.dispatcher.harness_in_use is None
    idle.add_instance("i-idle")
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == ["i-idle"]
