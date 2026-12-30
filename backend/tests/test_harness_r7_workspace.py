"""Phase 119 review round 7: the workspace fixes.

conf1/conf8  Docker: an operand this machine resolves outside the workspace
             asks, as it does on the host. Round 6 let some of them through
             as "the container's own file" unless they matched a lead-back
             rule, and two new spellings got past that rule
             (`/proc/self/cwd/../../../.git/config`, `/var/run/..`).
conf2        No Docker card claims a folder "reaches into" the workspace in
             the container: the lead-back wording is gone with the rule.
conf0        A recursive start keeps "found a git directory", "could not
             finish looking" and "cannot look on this instance" apart, all
             the way to the card. All three still ask.
conf6        Every name in a workspace message (the model's path, or a name
             read from disk) and in a shell reason is written in display
             form, so a name holding a newline never prints as two lines.

Same class, found while fixing:
- A /proc or /dev operand names a folder relative to the process that
  opens it (/proc/self/cwd, /dev/fd). The resolver is another process, so
  its answer is about the wrong folder: on a Linux host whose backend runs
  inside the workspace, `grep -rn url /proc/self/cwd` read unasked.
- `^...$` checks with re.match let a trailing newline through
  (`@scratch/name\\n`, a session id ending in a newline).

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import os
import stat as stat_mod
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness import workspace as ws
from app.harness.tools import git as git_tools
from app.harness.workspace import (
    LocalWorkspaceAdapter,
    RemoteGpuWorkspaceAdapter,
    SshExecutor,
)
from tests.harness_support import (
    LocalBashConnection,
    git_test,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)
from tests.test_harness_r5_workspace import (
    LOCAL_REGISTRY,
    REMOTE_REGISTRY,
    _ctx_for,
    _mirror_repo,
    _shell,
    _validate_local,
    assert_asks,
    assert_free,
    real,
)

SID = "hs_r7ws"
NL = "\n"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# =============================================================================
# conf1 / conf8 / conf2: Docker asks for an outside operand, in the host's words
# =============================================================================


async def test_docker_an_operand_outside_the_workspace_asks(tmp_path):
    """The host's verdict "outside" is no longer trusted to mean "the
    container's own file": the container's kernel and the image's own
    symlinks can lead such a path back to the workspace mount."""
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for("docker", root, tmp_path)
    climb = "/proc/self/cwd/../../.."
    for command, cwd in (
            # conf1: `..` after the /proc magic link climbs from the cwd
            (f"cat {climb}/.git/config", "src/lib"),
            (f"cat {climb}/vendor/deps.git/config", "src/lib"),
            (f"cat {climb}{root}/.git/config", None),
            ("cat /proc/thread-self/cwd/../../../.git/config", "src/lib"),
            ("cat /proc/1/cwd/../../../.git/config", "src/lib"),
            ("cat /dev/fd/../cwd/../../../.git/config", "src/lib"),
            (f"grep -rn url {climb}/vendor", "src/lib"),
            (f"rg -n url {climb}/third_party", "src/lib"),
            # conf8: /var/run is a link to /run in Debian images, so
            # `/var/run/..` is the container's `/`
            ("cat /var/run/../proc/self/cwd/.git/config", None),
            (f"cat /var/run/..{root}/.git/config", None),
            ("grep -rn url /var/run/../proc/self/cwd", None),
            ("grep -rn url /var/run/..", None),
            ("rg -n url /var/run/..", None),
            # the accepted cost: the container's own files ask too
            ("cat /etc/os-release", None),
            ("ls ..", None),
            ("grep -rn x /usr/lib/python3", None)):
        prepared = await _shell(registry, ctx, command, cwd=cwd)
        assert_asks(prepared, (command, cwd))
        for reason in prepared.risk.reasons:
            assert reason.startswith(("reads outside the workspace: ",
                                      "may read a git directory recursively: ")), \
                (command, reason)
            assert "reaches into" not in reason and "lead back" not in reason, reason
    # Ordinary work inside the workspace stays free.
    for command, cwd in (("cat src/app.py", None), ("cat README.md", None),
                         ("grep -rn url src", None), ("rg -n url src", None),
                         ("rg x .", "src"), ("grep -rn x .", "src"), ("ls src", None)):
        assert_free(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))


async def test_docker_reasons_are_the_hosts(tmp_path):
    """One wording everywhere; in Docker an outside path adds that the
    container may resolve it differently (that is all this machine knows)."""
    root = _mirror_repo(tmp_path)
    (tmp_path / "outside.txt").write_text("x\n")
    expected = {
        "cat .git/config":
            ["reads outside the workspace: .git/config (a git directory)"],
        "cat src/*.py":
            ["reads outside the workspace: src/*.py "
             "(a glob or expansion: cannot tell what it reads)"],
        "cat link/../README.md":
            ["reads outside the workspace: link/../README.md "
             "(`..` after a symlink: cannot tell what it reads)"],
        "grep -rn x /dev/shm":
            ["reads outside the workspace: /dev/shm "
             "(a /proc or /dev name: cannot tell what it reads)",
             "may read a git directory recursively: /dev/shm "
             "(cannot tell where it starts)"],
    }
    for side in ("local", "docker"):
        ctx, registry, _ = await _ctx_for(side, root, tmp_path)
        for command, reasons in expected.items():
            prepared = await _shell(registry, ctx, command)
            assert prepared.risk.reasons == reasons, (side, command, prepared.risk.reasons)
    host_ctx, _, _ = await _ctx_for("local", root, tmp_path)
    docker_ctx, _, _ = await _ctx_for("docker", root, tmp_path)
    host = await _shell(LOCAL_REGISTRY, host_ctx, "cat ../outside.txt")
    assert host.risk.reasons == ["reads outside the workspace: ../outside.txt"]
    docker = await _shell(LOCAL_REGISTRY, docker_ctx, "cat ../outside.txt")
    assert docker.risk.reasons == [
        "reads outside the workspace: ../outside.txt (as this computer resolves "
        "it; the container may resolve it differently)"]


def test_the_lead_back_special_case_is_gone():
    assert not hasattr(ws, "may_lead_back_in")
    assert not hasattr(ws, "OPERAND_OUTSIDE_MAY_LEAD_BACK")


# =============================================================================
# same class: /proc and /dev name a folder of the process that opens them
# =============================================================================


def test_which_paths_pass_through_proc_or_dev():
    through = ws.passes_through_proc_or_dev
    for path in ("/proc/self/cwd/x", "/proc", "//proc/self/cwd", "/./dev/fd/3",
                 "/usr/../proc/self/cwd", "/../proc/1/root", "/dev/stdin",
                 "/proc/self/cwd/../../../etc", "/r/src/../../../dev/fd/0"):
        assert through(path), path
    for path in ("/r/src/dev/x.py", "/r/proc/x", "/procfs/x", "/devices/x", "/",
                 "/var/run/../x", "/r/a/../b"):
        assert not through(path), path


def _linux_proc(monkeypatch):
    """This machine's view as a LINUX host would have it: /proc/self/cwd is
    a symlink to the resolving process's own cwd (here: the backend's)."""
    real_realpath, real_lstat, real_stat = os.path.realpath, os.lstat, os.stat
    magic = "/proc/self/cwd"

    def translate(path):
        path = os.fspath(path)
        if isinstance(path, str) and (path == magic or path.startswith(magic + "/")):
            return os.getcwd() + path[len(magic):]
        return path

    class _LinkStat:
        st_mode = stat_mod.S_IFLNK | 0o777

    def lstat(path, *args, **kwargs):
        if os.fspath(path) == magic:
            return _LinkStat()
        return real_lstat(translate(path), *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath",
                        lambda p, *a, **k: real_realpath(translate(p), *a, **k))
    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: real_stat(translate(p), *a, **k))


@pytest.mark.parametrize("side", ["local", "docker"])
async def test_a_proc_name_is_never_judged_by_the_resolvers_own_cwd(tmp_path, monkeypatch,
                                                                    side):
    """The backend was started from <root>/src (a Linux host). Its
    /proc/self/cwd is <root>/src, which holds no git directory, but the
    command's own /proc/self/cwd is the root, whose .git it then reads."""
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    monkeypatch.chdir(root / "src")
    _linux_proc(monkeypatch)
    for command in ("grep -rn url /proc/self/cwd", "rg -n url /proc/self/cwd",
                    "cat /proc/self/cwd/app.py"):
        prepared = await _shell(registry, ctx, command)
        assert_asks(prepared, (side, command))
        assert any("a /proc or /dev name" in r for r in prepared.risk.reasons), \
            prepared.risk.reasons


# =============================================================================
# conf0: found one / could not finish / cannot look, kept apart to the card
# =============================================================================


def _plain_workspace(tmp_path: Path) -> Path:
    """A workspace with no git directory anywhere: `big` holds 8 folders,
    `small` holds 1."""
    root = real(tmp_path) / "plain"
    for i in range(8):
        (root / "big" / f"d{i}").mkdir(parents=True)
    (root / "small" / "d0").mkdir(parents=True)
    (root / "small" / "d0" / "a.txt").write_text("a\n")
    return root


def test_the_walk_says_when_it_could_not_finish(tmp_path):
    # One start with a budget of its own (holds_git_dirs takes a list of
    # starts sharing one budget since review round 8).
    def holds(start, max_dirs, seconds):
        return ws._LOCAL_GIT_RULES["holds_git_dirs"]([start], max_dirs, seconds)[0]
    root = _plain_workspace(tmp_path)
    assert holds(str(root), 1000, 5.0) is False
    assert holds(str(root), 3, 5.0) is None           # too many folders: unknown
    assert holds(str(root), 1000, 0.0) is None        # out of time: unknown
    (root / "big" / "d7" / ".git").mkdir()
    assert holds(str(root), 1000, 5.0) is True


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_a_walk_that_gave_up_says_so_on_the_card(tmp_path, monkeypatch, side):
    root = _plain_workspace(tmp_path)
    ctx, registry, adapter = await _ctx_for(side, root, tmp_path)
    assert_free(await _shell(registry, ctx, "grep -rn a big"))
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_MAX_DIRS", 5)
    # small first: since review round 8 one command's walks share ONE
    # budget, so after big ran it out nothing would be left for small.
    _, starts = await adapter.judge_operands([], recursive=["small", "big"])
    assert starts == [None, ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN]
    for command in ("grep -rn a big", "rg a big"):
        prepared = await _shell(registry, ctx, command)
        assert_asks(prepared, command)                # gating is unchanged
        assert prepared.risk.reasons == [
            # Round 25: the same verdict now also covers a folder that
            # could not be listed, and the card names both causes.
            "may read a git directory recursively: big (could not check every "
            "folder: one could not be listed, or this command's check passed "
            "its limit of 5 folders or 2 seconds in all)"], prepared.risk.reasons


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_a_walk_that_found_one_says_it_reads_one(tmp_path, side):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    prepared = await _shell(registry, ctx, "grep -rn url third_party")
    assert prepared.risk.reasons == ["reads a git directory recursively: third_party"]


async def test_a_box_without_python_says_it_cannot_check(tmp_path):
    root = _plain_workspace(tmp_path)
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r7", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-r7", str(root), executor,
                                        allowed_roots=(str(real(tmp_path)),),
                                        python_bin="no-such-python-xyz")
    _, starts = await adapter.judge_operands([], recursive=["big"])
    assert starts == [ws.OPERAND_HOLDS_GIT_DIR_UNCHECKED]
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    prepared = await _shell(REMOTE_REGISTRY, ctx, "grep -rn a big")
    assert_asks(prepared)
    assert prepared.risk.reasons == [
        "may read a git directory recursively: big (cannot check on this instance)"]


# =============================================================================
# conf6: names in messages and reasons are in display form
# =============================================================================


def _one_line(message, name_shown):
    text = str(message)
    assert NL not in text, repr(text)
    assert name_shown in text, (name_shown, text)


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_workspace_refusals_name_the_path_in_display_form(tmp_path, side):
    root = real(make_git_repo(tmp_path / "repo", {"src/app.py": "x = 1\n"}))
    odd = root / f"zz{NL}src"
    odd.mkdir()
    (odd / "f.txt").write_text("hi\n")
    git_test(root, "init", "-q", "--bare", f"w{NL}q.git")         # a git dir by shape
    planted = root / f"p{NL}q"
    for name in ("objects", "refs"):
        (planted / name).mkdir(parents=True)
    _, _, adapter = await _ctx_for(side, root, tmp_path)
    cases = [
        (adapter.resolve(f"zz{NL}src/.git/config", for_write=True),
         '"zz\\nsrc/.git/config" is inside a .git directory'),
        (adapter.resolve(f"w{NL}q.git/config", for_write=True),
         '"w\\nq.git/config" is inside a git directory ("w\\nq.git")'),
        (adapter.resolve(f"p{NL}q/HEAD", for_write=True),
         '"p\\nq/HEAD": writing it would make "p\\nq" a git directory'),
        (adapter.resolve("app.py", cwd=f"zz{NL}src/f.txt"),
         '"zz\\nsrc/f.txt" is not a directory'),
        (adapter.list_files("*", path=f"zz{NL}src/.git"),
         '"zz\\nsrc/.git" is inside a git directory'),
        (adapter.list_files("*", path=f"zz{NL}src/f.txt"),
         '"zz\\nsrc/f.txt" is not a directory'),
        (adapter.grep("x", path=f"zz{NL}src/gone.txt"),
         '"zz\\nsrc/gone.txt" does not exist'),
        (adapter.remove_git_temp(f"/x{NL}y"),
         'refusing to delete "/x\\ny"'),
    ]
    for call, shown in cases:
        with pytest.raises(ws.WorkspaceError) as caught:
            await call
        _one_line(caught.value, shown)
    # The no-python3 branch of the same check, from its facts.
    facts = ws.PathFacts(str(root / f"n{NL}w"), str(root / f"n{NL}w"), False, False,
                         False, False, plants=ws.PLANT_UNKNOWN)
    with pytest.raises(ws.PathEscape) as caught:
        adapter._check(f"n{NL}w", facts, for_write=True, deny_git=True)
    _one_line(caught.value, '"n\\nw": the instance cannot check')


def test_messages_built_from_disk_names_are_one_line(tmp_path):
    base = real(tmp_path)
    odd = base / f"a{NL}b"
    odd.mkdir()
    # The fs ops program's own refusal (a write racing a new git dir).
    bare = base / f"b{NL}x"
    git_test(base, "init", "-q", "--bare", f"b{NL}x")
    refusal = ws._LOCAL_FS_OPS["_git_refusal"](str(base), [f"b{NL}x", "config"], True)
    assert refusal is not None and NL not in refusal, refusal
    # Docker's scan for git directories to keep read-only.
    os.symlink(str(bare), odd / ".git")
    with pytest.raises(ws.WorkspaceUnavailable) as caught:
        ws.git_metadata_to_protect(str(base))
    _one_line(caught.value, '"' + str(base) + '/a\\nb/.git"')
    os.unlink(odd / ".git")
    if os.geteuid() != 0:                 # root reads a folder whatever its mode
        locked = base / f"c{NL}d"
        locked.mkdir()
        locked.chmod(0)
        try:
            with pytest.raises(ws.WorkspaceUnavailable) as caught:
                ws.git_metadata_to_protect(str(base))
            _one_line(caught.value, "c\\nd")
        finally:
            locked.chmod(0o700)
    with pytest.raises(ws.WorkspaceUnavailable) as caught:
        ws.git_metadata_to_protect(str(bare))
    _one_line(caught.value, "the docker sandbox cannot run in")
    # A name taken from a stderr line cannot hold a newline (round 14), so
    # the one-line check uses a control character instead.
    _one_line(ws.docker_missing_command_text("img", "bash: a\x1bb: command not found\n"),
              '"a\\x1bb"')
    pin = ws.GitPin(git_dir=f"/g{NL}d", common_dir=f"/g{NL}d", work_tree=f"/w{NL}t")
    _one_line(ws.git_pin_broken(pin), '"/g\\nd"')
    _one_line(ws.git_dir_root_message(f"/r{NL}x", f"/g{NL}y"), '"/r\\nx" lies inside')
    _one_line(ws.git_dir_root_message(f"/r{NL}x", f"/r{NL}x"), '"/r\\nx" is itself')


def test_root_refusals_are_one_line(tmp_path):
    missing = real(tmp_path) / f"no{NL}such"
    with pytest.raises(ws.RootRefused) as caught:
        _validate_local(missing, real(tmp_path), tmp_path)
    _one_line(caught.value.message, "does not exist")
    with pytest.raises(ws.PathEscape) as caught:
        RemoteGpuWorkspaceAdapter("i-r7", f"/nowhere{NL}x", None,
                                  allowed_roots=(str(real(tmp_path)),))
    _one_line(caught.value, '"/nowhere\\nx" is not under')


async def test_a_remote_root_refusal_is_one_line(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r7", session_id=SID)
    with pytest.raises(ws.RootRefused) as caught:
        await ws.validate_remote_root(executor, str(real(tmp_path) / f"no{NL}such"),
                                      allowed_roots=(str(real(tmp_path)),))
    _one_line(caught.value.message, "does not exist on the instance")


def test_scratch_names_are_one_line_and_never_end_in_a_newline(tmp_path):
    for name in (f"a{NL}b", f"abc{NL}"):
        with pytest.raises(ws.PathEscape) as caught:
            ws.resolve_scratch(tmp_path, ["hs_x"], "@scratch/" + name)
        _one_line(caught.value, "is not a scratch file name")
    # A session id ending in a newline is no session id.
    with pytest.raises(ws.PathEscape):
        ws.scratch_dir_for(tmp_path, f"hs_x{NL}")
    with pytest.raises(ck.CheckpointError):
        ck._check_ids(f"hs_x{NL}", 1)


async def test_shell_reasons_name_the_operand_in_display_form(tmp_path):
    root = _mirror_repo(tmp_path)
    (root / f"zz{NL}src" / ".git").mkdir(parents=True)
    ctx, registry, _ = await _ctx_for("local", root, tmp_path)
    for command, cwd, shown in (
            (f"cat '../a{NL}b'", None, 'reads outside the workspace: "../a\\nb"'),
            (f"grep -r x 'zz{NL}src'", None,
             'reads a git directory recursively: "zz\\nsrc"'),
            ("ls", f"zz{NL}src/.git", 'runs inside a git directory: "zz\\nsrc/.git"')):
        prepared = await _shell(registry, ctx, command, cwd=cwd)
        assert_asks(prepared, command)
        for reason in prepared.risk.reasons:
            assert NL not in reason, repr(reason)
        assert any(shown in r for r in prepared.risk.reasons), prepared.risk.reasons
    prepared = await registry.prepare(
        tool_call("run_shell", {"command": "ls", "cwd": "README.md" + NL}), ctx)
    assert prepared.error is not None and NL not in prepared.error, prepared.error


def test_a_checkpoint_line_lists_names_in_display_form():
    # The row as the runtime stores it: names through _listed_names, which
    # is where they are put in display form (review round 8, conf1: the
    # row used to be built with raw names, which no writer stores).
    from app.harness.runtime import _listed_names
    line = git_tools._checkpoint_line({
        "id": "ck_1", "step_index": 2, "kind": "auto",
        "files_changed": _listed_names([{"status": "M", "path": f"a{NL}b"},
                                        {"status": "A", "path": "c"}])})
    _one_line(line, '"a\\nb", c')


async def test_a_local_adapter_is_unchanged_for_ordinary_names(tmp_path):
    """Control: an ordinary name is printed as it is (display_name leaves
    nearly every name alone)."""
    root = real(make_git_repo(tmp_path / "repo", {"src/app.py": "x = 1\n"}))
    adapter = LocalWorkspaceAdapter(str(root))
    with pytest.raises(ws.PathEscape, match=r"^src/app.py is not a directory$"):
        await adapter.list_files("*", path="src/app.py")
