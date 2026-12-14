"""Phase 119 review round 8: the workspace fixes.

conf0  GPU box (and Docker): the model's command runs in a LOGIN shell, so
       the box's profile runs first and could `cd` elsewhere or add an
       empty or relative PATH / LD_LIBRARY_PATH entry. The jail judged the
       command against the workspace folder and a PATH of absolute entries
       only; the line after the profile now puts both back (or refuses).
conf1  git_status's checkpoint lines: the stored names are already in
       display form (runtime._listed_names), so they are shown as they
       are, quoted once, exactly as data.checkpoints[].files_changed.
conf6  One command gets ONE walk budget for all its recursive operands
       (20,000 folders and 2 seconds in total), and the same folder is
       walked once. Past the budget the remaining operands ask.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import Database
from app.harness import checkpoints as ck
from app.harness import runtime as runtime_mod
from app.harness import workspace as ws
from app.harness.persistence import HarnessStore
from app.harness.tools import ToolRegistry
from app.harness.tools import git as git_tools
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)
from tests.test_harness_r2_workspace import _plant_programs, remote_adapter
from tests.test_harness_r5_workspace import (
    REMOTE_REGISTRY,
    _ctx_for,
    _shell,
    assert_free,
    real,
)

SID = "hs_r8ws"
NL = "\n"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# =============================================================================
# conf0: the box's login profile cannot move the command or add relative paths
# =============================================================================

# A login profile of the common shapes the jail did not expect: it prepends
# a variable that is unset (leaving an empty entry, "the current folder"),
# moves to $HOME, and prepends to an unset LD_LIBRARY_PATH (CUDA's line).
HOSTILE_PROFILE = ('export PATH="$EXTRA_BIN:$PATH"\n'
                   'cd "$HOME"\n'
                   'export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"\n')


def _box_with_profile(tmp_path, profile=HOSTILE_PROFILE):
    marker = tmp_path / "outside" / "RAN"
    marker.parent.mkdir(parents=True)
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    (conn.home / "secret.txt").write_text("SECRET-IN-HOME\n")
    (conn.home / ".bash_profile").write_text(profile)
    _plant_programs(root, marker, ["cat"])
    return root, adapter, conn, marker


async def _run_remote(adapter, tmp_path, command):
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    prepared = await _shell(REMOTE_REGISTRY, ctx, command)
    return prepared, await REMOTE_REGISTRY.execute(prepared, ctx)


async def test_a_box_profile_cannot_make_a_free_read_run_a_workspace_program(tmp_path):
    root, adapter, _, marker = _box_with_profile(tmp_path)
    prepared, output = await _run_remote(adapter, tmp_path, "cat README.md")
    assert_free(prepared)                      # the jail saw nothing to ask about
    assert not marker.exists(), f"the workspace's cat ran: {marker.read_text()!r}"
    assert "hello" in output.text, output.text


async def test_a_box_profile_cannot_move_a_free_read_out_of_the_workspace(tmp_path):
    _, adapter, _, _ = _box_with_profile(tmp_path)
    prepared, output = await _run_remote(adapter, tmp_path, "cat secret.txt")
    assert_free(prepared)                      # secret.txt is not in the workspace
    assert "SECRET-IN-HOME" not in output.text, output.text


async def test_after_the_profile_the_command_sees_the_judged_folder_and_paths(tmp_path):
    root, adapter, _, _ = _box_with_profile(tmp_path)
    result = await adapter.shell(
        'printf "%s\\n%s\\n%s\\n" "$PWD" "$PATH" "${LD_LIBRARY_PATH-UNSET}"', timeout=20)
    pwd, path, library = result.stdout.split("\n")[:3]
    assert pwd == str(root), result.stdout
    assert all(entry.startswith("/") for entry in path.split(":")), path
    assert library == "/usr/local/cuda/lib64", library     # the empty entry is gone
    # A profile that adds only relative entries leaves it unset, not "".
    _, adapter2, _, _ = _box_with_profile(tmp_path / "b", 'export LD_LIBRARY_PATH="lib::."\n')
    again = await adapter2.shell('printf "%s" "${LD_LIBRARY_PATH-UNSET}"', timeout=20)
    assert again.stdout == "UNSET", again.stdout


async def test_the_line_after_the_profile_survives_a_cd_function_and_nounset(tmp_path):
    """A profile's own `cd` function (one that activates a folder's venv,
    say) must not run when the wrapper goes back to the workspace, and a
    profile's `set -u` must not break the restore line."""
    profile = ('cd() { echo CD-FUNCTION-RAN >&2; builtin cd "$@"; }\n'
               'set -u\n')
    root, adapter, _, _ = _box_with_profile(tmp_path, profile)
    result = await adapter.shell('printf "%s" "$PWD"', timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout == str(root)
    assert "CD-FUNCTION-RAN" not in result.stderr, result.stderr
    assert "unbound" not in result.stderr, result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")
async def test_a_command_that_cannot_return_to_its_folder_does_not_run(tmp_path):
    """The profile leaves the folder unenterable: the command must refuse
    (exit 125) rather than run wherever the profile left it."""
    ran = tmp_path / "outside" / "COMMAND-RAN"
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    (ran.parent).mkdir()
    (conn.home / ".bash_profile").write_text(
        f'cd "$HOME"; chmod 000 {shlex.quote(str(root))}\n')
    try:
        result = await adapter.shell(f"echo yes > {shlex.quote(str(ran))}", timeout=20)
    finally:
        os.chmod(root, 0o755)
    assert result.exit_code == 125, (result.exit_code, result.stderr)
    assert not ran.exists(), "the command ran outside its folder"
    assert "nothing was run" in result.stderr, result.stderr
    # The wrapper's end line still did its job: no stray nonce text.
    assert ":none:" not in result.stderr


def test_docker_login_shell_also_restores_the_folder_and_paths(tmp_path):
    """The container's login shell gets the same line. Docker is not run:
    the exact script goes to local bash as a login shell whose HOME has
    the same hostile profile (an image could ship one)."""
    root = real(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"}))
    marker = tmp_path / "outside" / "RAN"
    marker.parent.mkdir()
    _plant_programs(root, marker, ["cat"])
    home = tmp_path / "image-home"
    home.mkdir()
    (home / "secret.txt").write_text("SECRET-IN-HOME\n")
    (home / ".bash_profile").write_text(HOSTILE_PROFILE)
    argv = ws.DockerExecutor("img", str(root)).container_argv(
        "cat README.md; cat secret.txt; printf '%s|%s' \"$PWD\" \"$LD_LIBRARY_PATH\"",
        cwd=str(root), timeout=30, name="manifold-hx-test")
    assert argv[-3:-1] == ["bash", "-lc"]
    done = subprocess.run(["/bin/bash", "-lc", argv[-1]], cwd=root,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
                          capture_output=True, timeout=20)
    out = done.stdout.decode()
    assert not marker.exists(), "the workspace's cat ran"
    assert "SECRET-IN-HOME" not in out
    assert out.startswith("hello\n"), out
    assert out.endswith(f"{root}|/usr/local/cuda/lib64"), out


def test_without_injection_restores_in_order_and_refuses_on_a_failed_cd():
    script = ws.without_injection("ls", cwd="/w/a b")
    first, second, third = script.split("\n")
    # Line 1: the shell option reset (review round 15), the unset, then the
    # locale pin (its own line, so the rest is parsed in the pinned locale).
    assert first == f"{ws.RESET_SHELL_OPTIONS}; {ws.UNSET_INJECTION}; {ws.PIN_LOCALE}"
    # Line 2: absolute PATH and LD_LIBRARY_PATH entries only, then the cd.
    assert second.startswith(ws.SANITIZE_REMOTE_PATH + "; "
                             + ws.SANITIZE_REMOTE_LIBRARY_PATH + "; ")
    assert "builtin cd -- '/w/a b' ||" in second and second.endswith("exit 125; }")
    assert third == "ls"


# =============================================================================
# conf1: checkpoint lines show the stored names quoted once
# =============================================================================


def test_a_stored_checkpoint_line_quotes_each_name_once():
    raw = [{"status": "M", "path": f"a{NL}b"}, {"status": "A", "path": 'say "hi".txt'},
           {"status": "M", "path": "plain.py"}]
    stored = runtime_mod._listed_names(raw)      # exactly what the runtime stores
    line = git_tools._checkpoint_line({"id": "ck_1", "step_index": 2, "kind": "auto",
                                       "files_changed": stored})
    assert line == 'ck_1 step 2: "a\\nb", "say \\"hi\\".txt", plain.py', line


async def test_git_status_text_and_data_name_checkpoint_files_alike(tmp_path):
    root = real(make_git_repo(tmp_path / "repo", {"README.md": "hi\n"}))
    db = Database(str(tmp_path / "harness.db"))
    try:
        store = HarnessStore(db)
        adapter = LocalWorkspaceAdapter(root)
        ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                         store=store)
        (root / f"a{NL}b").write_text("x\n")
        (root / 'say "hi".txt').write_text("y\n")
        made = await ck.create_checkpoint(adapter, ctx.session["id"], 1)
        db.add_harness_checkpoint({
            "id": "ckpt_000000000001", "session_id": ctx.session["id"], "step_index": 1,
            "git_ref": made["git_ref"], "base_commit": made["base_commit"],
            "commit_sha": made["commit_sha"],
            "files_changed": runtime_mod._listed_names(made["files_changed"]),
            "kind": "auto", "created_at": "2026-12-13T00:00:00Z"})
        registry = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False,
                                            mcp_specs=[], checkpoints_available=True)
        prepared = await registry.prepare(tool_call("git_status", {}), ctx)
        output = await registry.execute(prepared, ctx)
    finally:
        db.close()
    assert output.ok, output.text
    line = next(l for l in output.text.split("\n") if l.startswith("ckpt_000000000001"))
    shown = sorted(line.split(": ", 1)[1].split(", "))
    data = sorted(item["path"] for item in output.data["checkpoints"][0]["files_changed"])
    assert shown == data == ['"a\\nb"', '"say \\"hi\\".txt"'], (line, data)


# =============================================================================
# conf6: one walk budget per command
# =============================================================================


def _forest(base: Path, names, folders_each: int) -> Path:
    """A plain repository (no nested git dir) whose top folders `names`
    each hold `folders_each` folders in all (itself included)."""
    root = real(make_git_repo(base / "repo", {"README.md": "x\n"}))
    for name in names:
        (root / name).mkdir()
        for i in range(folders_each - 1):
            (root / name / f"d{i}").mkdir()
    return root


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_the_folder_budget_is_shared_by_all_recursive_operands(tmp_path, side,
                                                                     monkeypatch):
    # Each folder alone fits in 10 folders; the two together (9 + 3) do not.
    root = _forest(tmp_path, ["big", "small"], 0)
    for i in range(8):
        (root / "big" / f"d{i}").mkdir(parents=True)
    for i in range(2):
        (root / "small" / f"d{i}").mkdir(parents=True)
    _, _, adapter = await _ctx_for(side, root, tmp_path)
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_MAX_DIRS", 10)
    assert (await adapter.judge_operands([], recursive=["big"]))[1] == [None]
    assert (await adapter.judge_operands([], recursive=["small"]))[1] == [None]
    _, starts = await adapter.judge_operands([], recursive=["big", "small"])
    assert starts == [None, ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN], starts


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_the_same_folder_is_walked_once(tmp_path, side, monkeypatch):
    # big holds 9 folders: walked three times it would pass the budget of 10.
    root = _forest(tmp_path, ["big"], 9)
    _, _, adapter = await _ctx_for(side, root, tmp_path)
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_MAX_DIRS", 10)
    _, starts = await adapter.judge_operands([], recursive=["big", "big/.", "./big/d0/.."])
    assert starts == [None, None, None], starts


async def test_the_time_budget_is_shared_by_all_recursive_operands(tmp_path, monkeypatch):
    """A clock that moves 0.25 s each time the walk reads it: each of four
    3-folder walks alone takes 0.75 s, well inside 2 s; one command naming
    all four may spend 2 s in total, so the last two give up (and ask)."""
    root = _forest(tmp_path, ["w0", "w1", "w2", "w3"], 3)
    clock = SimpleNamespace(now=0.0)

    def monotonic():
        clock.now += 0.25
        return clock.now

    monkeypatch.setitem(ws._LOCAL_GIT_RULES, "time", SimpleNamespace(monotonic=monotonic))
    adapter = LocalWorkspaceAdapter(root)
    _, starts = await adapter.judge_operands([], recursive=["w0", "w1", "w2", "w3"])
    assert starts == [None, None, ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN,
                      ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN], starts


class _SlowOs:
    """The os module, with every folder listing 5 ms slower: a walk over
    a slow (network) filesystem, without building a huge tree."""

    def __getattr__(self, name):
        return getattr(os, name)

    def scandir(self, path):
        time.sleep(0.005)
        return os.scandir(path)


async def test_a_command_with_many_slow_operands_answers_within_one_budget(tmp_path,
                                                                           monkeypatch):
    """Twenty distinct recursive starts whose walks each run out of time:
    the whole command gets ONE time budget (here 0.5 s), so it answers in
    about that long; it used to take twenty budgets (10 s)."""
    root = _forest(tmp_path, [f"t{i}" for i in range(20)], 200)
    monkeypatch.setitem(ws._LOCAL_GIT_RULES, "os", _SlowOs())
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_SECONDS", 0.5)
    adapter = LocalWorkspaceAdapter(root)
    started = time.monotonic()
    _, starts = await adapter.judge_operands([], recursive=[f"t{i}" for i in range(20)])
    took = time.monotonic() - started
    assert starts == [ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN] * 20, starts
    assert took < 2.0, f"took {took:.1f} s"


async def test_a_remote_resolver_that_times_out_says_so(tmp_path, monkeypatch):
    root = real(make_git_repo(tmp_path / "repo", {"README.md": "x\n"}))
    _, _, adapter = await _ctx_for("remote", root, tmp_path)

    async def slow(*args, **kwargs):
        return ws.ExecResult(None, "", "", timed_out=True)

    monkeypatch.setattr(adapter, "_exec", slow)
    with pytest.raises(ws.WorkspaceUnavailable, match="timed out"):
        await adapter.judge_operands([], recursive=["."])
