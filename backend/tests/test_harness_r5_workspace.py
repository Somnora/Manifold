"""Phase 119 review round 5: the workspace fixes, by class.

(A) One rule for "is this in a git directory", used by every check:
    conf4  the shell jail's cwd, its logical-cd path and the Docker operands
           use the shared rule (name in any case, or git's shape);
    cont3  a recursive content reader (grep -r, rg) asks when its start
           directory HOLDS a git directory, found by a bounded walk;
    conf5  a root that is, or lies inside, a git directory is refused.
(B) Python's text helpers are wider than git's rules:
    conf6  the pin reads a gitfile exactly as git does (trailing CR/LF, a
           symlinked gitfile), paths are never cut at U+2028 and friends,
           and a repository nothing changed is never called "changed".
(C) A process outcome is never reported from a guess:
    conf7  the remote wrapper refuses to run without its nonce, and an
           interrupt while the command is being started leaves nothing that
           can run later;
    conf8  restart recovery signals a recorded id only on a start-time
           match (a group whose first process is gone is left alone);
    cont1  a remote command that had already ended before the stop keeps
           its exit code.
(D) No in-band marker that is a legal path:
    conf20 the remote listing separates its two lists with an empty record,
           and a file name holding a line break cannot forge a grep match.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness import workspace as ws
from app.harness.tools import ToolRegistry
from app.harness.tools import files as files_tools
from app.harness.workspace import (
    LocalExecutor,
    LocalWorkspaceAdapter,
    RemoteGpuWorkspaceAdapter,
    RootRefused,
    SshExecutor,
)
from tests.harness_support import (
    PATIENCE_SECONDS,
    FakeDockerExecutor,
    LocalBashConnection,
    git_test,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)

SID = "hs_r5ws"
TOKEN = "ghp_R5FAKETOKEN42"
TOKEN_URL = f"https://user:{TOKEN}@example.invalid/x.git"
RG = shutil.which("rg") or next(
    (p for p in ("/opt/homebrew/bin/rg", "/usr/local/bin/rg") if os.path.exists(p)), None)
needs_rg = pytest.mark.skipif(RG is None, reason="ripgrep is not installed")

LOCAL_REGISTRY = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False,
                                          mcp_specs=[], checkpoints_available=True)
REMOTE_REGISTRY = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                           mcp_specs=[], checkpoints_available=True)
SIDES = ["local", "remote"]


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def real(path) -> Path:
    return Path(os.path.realpath(path))


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                           capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _remote(root, tmp_path, conn_class=LocalBashConnection):
    conn = conn_class(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-r5", os.path.realpath(root), executor,
                                        allowed_roots=(os.path.realpath(tmp_path),))
    return adapter, conn


async def _ctx_for(side: str, root, tmp_path):
    """(ctx, registry, adapter) over an existing root: a host session, a
    Docker session (FakeDockerExecutor: Docker never runs) or a GPU box."""
    if side == "remote":
        adapter, _ = _remote(root, tmp_path)
        registry, sandbox, kind = REMOTE_REGISTRY, "remote", "remote_gpu"
    elif side == "docker":
        adapter = LocalWorkspaceAdapter(root, executor_for_shell=FakeDockerExecutor(root))
        registry, sandbox, kind = LOCAL_REGISTRY, "docker", "local"
    else:
        adapter = LocalWorkspaceAdapter(root)
        registry, sandbox, kind = LOCAL_REGISTRY, "host", "local"
    session = tool_session(session_id=SID, sandbox=sandbox, workspace_kind=kind)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    return ctx, registry, adapter


async def _shell(registry, ctx, command, cwd=None):
    args = {"command": command}
    if cwd is not None:
        args["cwd"] = cwd
    prepared = await registry.prepare(tool_call("run_shell", args), ctx)
    assert prepared.error is None, prepared.error
    return prepared


def assert_asks(prepared, note=""):
    assert prepared.approval_class is not None, (note, prepared.risk)
    assert prepared.risk.level != "read_only", (note, prepared.risk)


def assert_free(prepared, note=""):
    assert prepared.approval_class is None and prepared.risk.level == "read_only", \
        (note, prepared.risk)


def _mirror_repo(base: Path) -> Path:
    """An ordinary repository holding: a bare mirror `vendor/deps.git` whose
    config has a token, a nested clone `third_party/dep`, a symlink
    `link -> sub/inner`, and plain source under `src/`."""
    root = real(make_git_repo(base / "repo", {
        "README.md": "hi\n", "src/app.py": "url = 1\n", "src/lib/util.py": "x = 2\n",
        "sub/inner/note.txt": "note\n", ".gitignore": "third_party/\n"}))
    (root / "vendor").mkdir()
    git_test(root / "vendor", "init", "-q", "--bare", "deps.git")
    git_test(root / "vendor" / "deps.git", "config", "remote.origin.url", TOKEN_URL)
    make_git_repo(root / "third_party" / "dep", {"lib.py": "y = 1\n"})
    git_test(root / "third_party" / "dep", "remote", "add", "origin", TOKEN_URL)
    os.symlink("sub/inner", root / "link")
    return root


# =============================================================================
# (A) conf4: the shell jail uses the one git-dir rule everywhere
# =============================================================================


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_shell_with_its_cwd_inside_a_bare_mirror_asks(tmp_path, side):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    for command in ("rg -n url", "grep -rn url", "cat config", "ls"):
        prepared = await _shell(registry, ctx, command, cwd="vendor/deps.git")
        assert_asks(prepared, command)
        assert any("git directory" in r for r in prepared.risk.reasons), prepared.risk
    # A cwd that is an ordinary folder is still free.
    assert_free(await _shell(registry, ctx, "ls", cwd="src"))


@pytest.mark.parametrize("side", SIDES)
async def test_a_logical_cd_that_ends_in_a_mirror_asks(tmp_path, side):
    """`cd ../link/..` from sub/ is the root to bash (it drops `link` as
    text) but sub/ to the kernel, so the operand after it has two readings."""
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    prepared = await _shell(registry, ctx, "cd ../link/.. && cat vendor/deps.git/config",
                            cwd="sub")
    assert_asks(prepared)


async def test_a_logical_cd_then_an_operand_through_another_link_asks(tmp_path):
    """The mixed reading (found in round 5): bash moves by text, the kernel
    then opens the operand physically. `cd a/link/..` lands in a/, where
    `out/../SECRET.txt` leaves the root through the symlink `out`. Neither
    the all-physical nor the all-text reading of the joined path said so."""
    root = real(make_git_repo(tmp_path / "repo", {"b/c/d/x.txt": "x\n", "a/keep.txt": "k\n"}))
    outside = tmp_path / "outside" / "dir"
    outside.mkdir(parents=True)
    (tmp_path / "outside" / "SECRET.txt").write_text("top-secret\n")
    os.symlink(root / "b" / "c" / "d", root / "a" / "link")
    os.symlink(outside, root / "a" / "out")
    ctx, registry, adapter = await _ctx_for("local", root, tmp_path)
    assert_asks(await _shell(registry, ctx, "cd a/link/.. && cat out/../SECRET.txt"))
    # The operand check says which operand: the one whose `..` drops a link.
    assert await adapter.operand_check(["a/link/..", "a/keep.txt"]) == ["a/link/.."]
    # `..` that drops an ordinary folder has one reading and stays free,
    # also after going through a link.
    assert await adapter.operand_check(["a/../a/keep.txt", "a/link/../d/x.txt"]) == \
        ["a/link/../d/x.txt"]
    assert await adapter.operand_check(["b/c/../c/d/x.txt", "a/link/x.txt"]) == []


async def test_docker_operands_use_the_shared_git_dir_rule(tmp_path):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for("docker", root, tmp_path)
    for command in ("cat vendor/deps.git/config", "cd vendor/deps.git && cat config",
                    "head -3 vendor/deps.git/HEAD", "cat third_party/dep/.git/config"):
        prepared = await _shell(registry, ctx, command)
        assert_asks(prepared, command)
        # Round 7: Docker uses the host's words, "reads outside the
        # workspace: X (a git directory)".
        assert any("(a git directory)" in r for r in prepared.risk.reasons), prepared.risk
    # An operand that cannot be told asks, as on the host: a glob can expand
    # into the mirror, and a `..` after a symlink has two readings.
    for command in ("cat vendor/*/config", "cat src/*.py", "cd link/.. && cat README.md"):
        prepared = await _shell(registry, ctx, command)
        assert_asks(prepared, command)
        assert any("cannot tell what it reads" in r for r in prepared.risk.reasons), \
            prepared.risk
    # Ordinary reads stay free. Since round 7 a path outside the root asks,
    # as on the host: the container can resolve it back into the workspace.
    for command in ("cat README.md", "ls src", "grep -rn url src"):
        assert_free(await _shell(registry, ctx, command), command)
    assert_asks(await _shell(registry, ctx, "cat /etc/os-release ../x"))
    # A recursive read above the mirror asks in Docker too.
    assert_asks(await _shell(registry, ctx, "grep -rn url vendor"))


# =============================================================================
# (A) cont3: a recursive content reader above a git directory asks
# =============================================================================


@pytest.mark.parametrize("side", SIDES)
async def test_a_recursive_read_above_a_mirror_or_a_nested_repo_asks(tmp_path, side):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    for command, cwd in (("grep -rn url vendor", None), ("rg -n url vendor", None),
                         ("grep -r ghp_ third_party", None),
                         ("grep -r ghp_ third_party/dep", None),
                         ("grep -rn url", "vendor"), ("rg -n ghp_", "third_party")):
        prepared = await _shell(registry, ctx, command, cwd=cwd)
        assert_asks(prepared, (command, cwd))
        assert any("git directory recursively" in r for r in prepared.risk.reasons), \
            prepared.risk
    # A folder with no git directory in it is still searched unasked.
    for command, cwd in (("grep -rn url src", None), ("rg -n url src", None),
                         ("grep -rn x", "src"), ("rg -n note sub", None)):
        assert_free(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))


@pytest.mark.parametrize("side", SIDES)
async def test_a_recursive_read_of_a_plain_folder_of_clones_asks(tmp_path, side):
    """A root that is not a repository has no pinned git dir at all; the
    clones inside it are found by the walk."""
    root = real(tmp_path / "code")
    make_git_repo(root / "app", {"main.py": "x = 1\n"})
    git_test(root / "app", "remote", "add", "origin", TOKEN_URL)
    (root / "docs").mkdir()
    (root / "docs" / "a.md").write_text("ghp_ is a prefix\n")
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    assert ctx.git_dirs == ()
    assert_asks(await _shell(registry, ctx, "grep -r ghp_ ."))
    assert_asks(await _shell(registry, ctx, "rg -n ghp_"))
    assert_free(await _shell(registry, ctx, "grep -r ghp_ docs"))


@pytest.mark.parametrize("side", SIDES)
async def test_a_recursive_walk_that_hits_its_cap_asks(tmp_path, side, monkeypatch):
    root = real(make_git_repo(tmp_path / "repo", {
        f"src/d{i}/f.txt": "x\n" for i in range(12)}))
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    assert_free(await _shell(registry, ctx, "grep -rn x src"))
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_MAX_DIRS", 5)
    prepared = await _shell(registry, ctx, "grep -rn x src")
    assert_asks(prepared)          # "could not finish" is never "holds none"
    assert any("git directory recursively" in r for r in prepared.risk.reasons)


def test_the_walk_for_git_dirs_follows_the_shared_rule(tmp_path):
    # One start with a budget of its own (holds_git_dirs takes a list of
    # starts sharing one budget since review round 8).
    def holds(start, max_dirs, seconds):
        return ws._LOCAL_GIT_RULES["holds_git_dirs"]([start], max_dirs, seconds)[0]
    plain = tmp_path / "plain"
    (plain / "a" / "b").mkdir(parents=True)
    (plain / "a" / "HEAD").write_text("just a file\n")       # not a git dir by itself
    assert holds(str(plain), 1000, 5.0) is False
    (plain / "a" / "b" / ".GIT").mkdir()                     # the name, in any case
    assert holds(str(plain), 1000, 5.0) is True
    shaped = tmp_path / "shaped"
    (shaped / "x" / "mirror").mkdir(parents=True)
    for name in ("objects", "refs"):
        (shaped / "x" / "mirror" / name).mkdir()
    (shaped / "x" / "mirror" / "HEAD").write_text("ref: refs/heads/main\n")
    assert holds(str(shaped), 1000, 5.0) is True              # git's shape
    # A submodule's or worktree's `.git` FILE is one line of text, not a git dir.
    gitfile = tmp_path / "gitfile"
    (gitfile / "sub").mkdir(parents=True)
    (gitfile / "sub" / ".git").write_text("gitdir: ../../elsewhere\n")
    assert holds(str(gitfile), 1000, 5.0) is False
    # Out of budget: None, "cannot tell", which is never "none" (False)
    # and, since round 7, never "found one" (True) either.
    assert holds(str(plain.parent), 1, 5.0) is None
    assert holds(str(plain), 1000, 0.0) is None


# =============================================================================
# (A) conf5: a root that is, or lies inside, a git directory is refused
# =============================================================================


def _validate_local(path, allowed, tmp_path):
    return ws.validate_local_root(
        str(path), local_roots=[str(allowed)], data_dirs=[str(tmp_path / "data")],
        backend_dir=str(tmp_path / "backend"), home=str(tmp_path / "home"))


def _bare_with_worktree(base: Path) -> tuple[Path, Path]:
    """`git clone --bare` plus `git worktree add main` inside it."""
    source = make_git_repo(base / "source", {"README.md": "hi\n"})
    bare = real(base) / "project.git"
    git_test(base, "clone", "-q", "--bare", str(source), str(bare))
    git_test(bare, "config", "remote.origin.url", TOKEN_URL)
    git_test(bare, "worktree", "add", "-q", "main")
    return bare, bare / "main"


def test_a_local_root_that_is_or_lies_inside_a_git_directory_is_refused(tmp_path):
    allowed = real(tmp_path) / "work"
    allowed.mkdir()
    bare, worktree = _bare_with_worktree(allowed)
    repo = real(make_git_repo(allowed / "repo", {"src/a.py": "x\n"}))
    for path in (bare, worktree, repo / ".git", repo / ".git" / "hooks"):
        with pytest.raises(RootRefused) as refused:
            _validate_local(path, allowed, tmp_path)
        assert refused.value.status == 409
        assert "git directory" in refused.value.message, refused.value.message
    # An ordinary repository, and a folder inside its work tree, are fine.
    assert _validate_local(repo, allowed, tmp_path) == repo
    assert _validate_local(repo / "src", allowed, tmp_path) == repo / "src"


async def test_a_remote_root_that_is_or_lies_inside_a_git_directory_is_refused(tmp_path):
    box = real(tmp_path) / "box"
    box.mkdir()
    bare, worktree = _bare_with_worktree(box)
    repo = real(make_git_repo(box / "repo", {"src/a.py": "x\n"}))
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    for path in (bare, worktree, repo / ".git"):
        with pytest.raises(RootRefused) as refused:
            await ws.validate_remote_root(executor, str(path), allowed_roots=(str(box),))
        assert "git directory" in refused.value.message, refused.value.message
    assert await ws.validate_remote_root(executor, str(repo),
                                         allowed_roots=(str(box),)) == str(repo)


@pytest.mark.skipif(
    tuple(map(int, re.findall(r"\d+", subprocess.run(
        ["git", "--version"], capture_output=True, text=True).stdout)[:2])) < (2, 38),
    reason="older git has no safe.bareRepository; Manifold uses no git there either way")
async def test_git_saying_it_will_not_use_a_bare_repository_is_reported_as_that(tmp_path):
    """The stored reason came out as "not a git repository" for a bare
    repository git refused under safe.bareRepository=explicit."""
    bare, _ = _bare_with_worktree(real(tmp_path))
    adapter = LocalWorkspaceAdapter(bare)
    pin = await adapter.git_pin()
    assert pin.work_tree is None
    assert "bare repository" in pin.reason and "not a git repository" not in pin.reason


def test_docker_refuses_a_root_that_has_the_shape_of_a_git_directory(tmp_path):
    bare, _ = _bare_with_worktree(real(tmp_path))
    with pytest.raises(ws.WorkspaceUnavailable) as refused:
        ws.git_metadata_to_protect(str(bare))
    assert "git directory" in str(refused.value)


# =============================================================================
# (B) conf6: the pin reads what git reads
# =============================================================================


def _worktree(base: Path, name: str = "wt") -> tuple[Path, Path]:
    main = real(make_git_repo(base / "main", {"README.md": "hi\n"}))
    wt = real(base) / name
    git_test(main, "worktree", "add", "-q", str(wt), "-b", "wtb")
    return main, wt


async def _adapter_for(side, root, tmp_path):
    if side == "local":
        return LocalWorkspaceAdapter(root)
    return _remote(root, tmp_path)[0]


async def _assert_git_works(adapter, note=""):
    ok, why = await ck.checkpoint_support(adapter)
    assert ok is True, (note, why)
    listed, _ = await adapter.list_files("**")
    assert "README.md" in listed, (note, listed)
    matches, _, _ = await adapter.grep("hi")
    assert [m[0] for m in matches] == ["README.md"], (note, matches)
    status = await adapter.git(["status", "--porcelain"], acting=False)
    assert status.exit_code == 0, (note, status.stderr)


@pytest.mark.parametrize("ending", ["\r\n", "\r", "\r\r\n", "\n\n", ""])
@pytest.mark.parametrize("side", SIDES)
async def test_a_gitfile_with_any_trailing_cr_or_lf_keeps_the_pin(tmp_path, side, ending):
    """git strips every trailing CR and LF from a gitfile (read_gitfile)."""
    _, wt = _worktree(tmp_path)
    gitfile = wt / ".git"
    gitfile.write_bytes(gitfile.read_bytes().rstrip(b"\r\n") + ending.encode())
    assert git_test(wt, "status", "--porcelain").returncode == 0     # git accepts it
    await _assert_git_works(await _adapter_for(side, wt, tmp_path), repr(ending))


@pytest.mark.parametrize("side", SIDES)
async def test_a_relative_gitfile_keeps_the_pin(tmp_path, side):
    main, wt = _worktree(tmp_path)
    target = os.path.relpath(main / ".git" / "worktrees" / "wt", wt)
    (wt / ".git").write_text(f"gitdir: {target}\r\n")
    assert git_test(wt, "status", "--porcelain").returncode == 0
    await _assert_git_works(await _adapter_for(side, wt, tmp_path))


@pytest.mark.parametrize("side", SIDES)
async def test_a_symlinked_gitfile_keeps_the_pin(tmp_path, side):
    """git reads `.git` through a symlink (it stats the path)."""
    _, wt = _worktree(tmp_path)
    elsewhere = real(tmp_path) / "the-gitfile"
    elsewhere.write_bytes((wt / ".git").read_bytes())
    os.unlink(wt / ".git")
    os.symlink(elsewhere, wt / ".git")
    assert git_test(wt, "status", "--porcelain").returncode == 0
    await _assert_git_works(await _adapter_for(side, wt, tmp_path))


# Characters str.splitlines() breaks a line at, which are ordinary bytes in
# a path to git and to the kernel.
ODD_PATH_CHARS = {"u2028": " ", "u2029": " ", "u0085": "\x85", "fs": "\x1c",
                  "gs": "\x1d", "ff": "\x0c", "vt": "\x0b", "cr": "\r", "lf": "\n"}


@pytest.mark.parametrize("where", ["middle", "start"])
@pytest.mark.parametrize("char", list(ODD_PATH_CHARS))
@pytest.mark.parametrize("side", SIDES)
async def test_a_root_whose_path_holds_a_line_separator_keeps_its_pin(tmp_path, side,
                                                                    char, where):
    ch = ODD_PATH_CHARS[char]
    name = f"proj{ch}x" if where == "middle" else f"{ch}proj"
    root = real(make_git_repo(real(tmp_path) / "outer" / name, {"README.md": "hi\n"}))
    adapter = await _adapter_for(side, root, tmp_path)
    pin = await adapter.git_pin()
    assert pin.work_tree == str(root) and pin.git_dir == str(root / ".git"), pin
    await _assert_git_works(adapter, repr(name))
    # A write is not mistaken for one "inside the repository's git directory".
    await adapter.write_text("new.txt", "x\n")
    assert (root / "new.txt").read_text() == "x\n"


async def test_a_pin_that_cannot_be_followed_at_the_start_is_never_called_a_change(
        tmp_path, monkeypatch):
    """If Manifold's reader cannot follow `.git` to where git says the
    repository is at the very start, nothing "changed": git tools are off,
    with a reason that says only that."""
    root = real(make_git_repo(tmp_path / "repo"))
    monkeypatch.setattr(ws, "where_git_entry_leads", lambda entry: None)
    adapter = LocalWorkspaceAdapter(root)
    ok, why = await ck.checkpoint_support(adapter)
    assert ok is False
    assert "changed" not in why and "no longer" not in why, why
    assert "could not follow" in why, why
    # The jail still knows the git dir.
    assert await adapter.git_dirs() == (str(root / ".git"),)


async def test_a_gitfile_changed_during_the_session_is_still_refused(tmp_path):
    """The control for the test above: a real change is still caught."""
    _, wt = _worktree(tmp_path)
    for side in SIDES:
        adapter = await _adapter_for(side, wt, tmp_path)
        assert (await ck.checkpoint_support(adapter))[0] is True
        original = (wt / ".git").read_bytes()
        fake = real(make_git_repo(tmp_path / side / "fake")) / ".git"
        (wt / ".git").write_text(f"gitdir: {fake}\n")
        try:
            with pytest.raises(ws.GitPinBroken):
                await adapter.git(["status", "--porcelain"], acting=False)
        finally:
            (wt / ".git").write_bytes(original)


def test_gitfile_and_commondir_are_read_as_git_reads_them(tmp_path):
    target = tmp_path / "real git"
    target.mkdir()
    entry = tmp_path / "entry"
    for text, leads in (
            (f"gitdir: {target}\n", True), (f"gitdir: {target}\r\n\r\n", True),
            (f"gitdir: {target}", True), ("gitdir: real git\n", True),
            (f"gitdir:{target}\n", False),          # git needs "gitdir: " exactly
            (f" gitdir: {target}\n", False),
            (f"gitdir: {target} \n", False),         # a trailing space is part of the path
            (f"junk\ngitdir: {target}\n", False),    # only at the very start
            (f"gitdir: {target}\nmore\n", False)):   # the whole rest is the path
        entry.write_text(text)
        found = ws.where_git_entry_leads(str(entry))
        assert (found == os.path.realpath(target)) is leads, (text, found)


def test_a_capped_diff_is_cut_at_newlines_only():
    """U+2028 inside a line is not a line break in a file or in a diff."""
    diff = "\n".join(f"+line {i} -looks like a removed line" for i in range(10))
    capped = files_tools.cap_diff_lines(diff, max_lines=3)
    assert capped.split("\n")[:3] == diff.split("\n")[:3]
    assert "showing 3 of 10 lines" in capped


# =============================================================================
# (C) conf7: nothing runs without the nonce, or after an interrupted start
# =============================================================================


def _wrapper_exit(conn: LocalBashConnection, command: str, stdin: bytes) -> int:
    done = subprocess.run(["/bin/bash", "-c", command], env=conn.env(), input=stdin,
                          capture_output=True, timeout=PATIENCE_SECONDS)
    return done.returncode


@pytest.mark.parametrize("stdin", [b"", b"\n", b"\nsecond line\n"])
def test_the_streaming_wrapper_refuses_to_run_without_its_nonce(tmp_path, stdin):
    """EOF (the client is gone) or an empty first line: exit 125 before the
    command, its session or its pidfile exist."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    marker = tmp_path / "ran.txt"
    command = executor.wrap(f"echo ran > {marker}", cwd=str(tmp_path), timeout=20,
                            env=None, handle="abc123")
    assert _wrapper_exit(conn, command, stdin) == 125
    assert not marker.exists()
    assert not (conn.home / ".manifold").exists()
    # With its nonce, the same wrapper runs the command.
    assert _wrapper_exit(conn, command, b"0123456789abcdef\n") == 0
    assert marker.exists()


class _SlowExecReply(LocalBashConnection):
    """sshd starts the wrapper as soon as it gets the exec request and only
    then answers; this connection answers late. A cancelled wait leaves the
    started process and its stdin alone, exactly as asyncssh does."""

    def __init__(self, workdir):
        super().__init__(workdir)
        self.delay = 0.6
        self.started: list = []
        self.started_commands: list[str] = []

    async def create_process(self, command, **kwargs):
        process = await super().create_process(command, **kwargs)
        self.started.append(process)
        self.started_commands.append(command)
        await asyncio.sleep(self.delay)
        return process


async def test_an_interrupt_while_a_remote_command_is_starting_leaves_nothing_to_run_later(
        tmp_path):
    conn = _SlowExecReply(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    marker = tmp_path / "ran.txt"
    infos: list = []
    task = asyncio.ensure_future(executor.run(
        f"echo ran > {marker}; sleep 30", cwd=str(real(tmp_path)), timeout=60,
        on_start=infos.append))
    while not conn.started:
        await asyncio.sleep(0.01)
    task.cancel()                       # lands while the exec reply is awaited
    with pytest.raises(asyncio.CancelledError):
        await task
    assert infos == []                  # the command never started: no process record
    wrapper = conn.started[0]._proc
    try:
        # The channel is closed once it arrives, so the wrapper sees EOF in
        # place of its nonce and refuses to run. Nothing is left that could
        # run when the connection closes later.
        assert await asyncio.wait_for(wrapper.wait(), 10) == 125
        assert not marker.exists()
        assert not list((conn.home / ".manifold").rglob("*.pid")) \
            if (conn.home / ".manifold").exists() else True
    finally:
        kill_quietly(wrapper.pid)


async def test_run_shell_says_when_an_interrupted_command_never_started(tmp_path):
    root = real(make_git_repo(tmp_path / "repo"))
    adapter, conn = _remote(root, tmp_path, conn_class=_SlowExecReply)
    conn.delay = 0.0
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu",
                           gated=())
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    marker = tmp_path / "ran.txt"
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": f"echo ran > {marker}; sleep 30"}), ctx)
    assert prepared.error is None
    conn.delay = 5.0
    task = asyncio.ensure_future(REMOTE_REGISTRY.execute(prepared, ctx))
    # The cwd lookup and the mount guard come first; wait until the command's
    # own process is there, then interrupt while its reply is awaited.
    deadline = time.monotonic() + 20
    while not any("ran.txt" in command for command in conn.started_commands):
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    conn.delay = 0.0
    text = REMOTE_REGISTRY.interrupted_text(prepared)
    assert text is not None and "did not run" in text, text
    assert prepared.extra["interrupted_ok"] is False      # it never ran: not "unknown"
    assert recorder.starts == []
    for process in conn.started:
        kill_quietly(process._proc.pid)
    assert not marker.exists()


async def test_an_interrupt_while_a_host_command_is_starting_still_stops_it(
        tmp_path, monkeypatch):
    """The host twin: the process exists as soon as it is forked, a moment
    before the call that creates it returns. A cancel in that moment must
    still stop its session and hand the caller its record."""
    real_create = asyncio.create_subprocess_exec
    created: list = []

    async def slow_create(*argv, **kwargs):
        proc = await real_create(*argv, **kwargs)
        created.append(proc)
        await asyncio.sleep(0.5)
        return proc

    monkeypatch.setattr(ws.asyncio, "create_subprocess_exec", slow_create)
    marker = tmp_path / "ran.txt"
    infos: list = []
    executor = LocalExecutor(kill_grace_seconds=0.5)
    task = asyncio.ensure_future(executor.run(
        f"sleep 30 & echo $! > {marker}; wait", cwd=str(tmp_path), timeout=60,
        on_start=infos.append))
    while not created:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)            # the command has started its background job
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    monkeypatch.undo()
    leader = created[0].pid
    try:
        assert len(infos) == 1 and infos[0].pid == leader
        assert infos[0].stop_confirmed is True
        assert not pid_alive(leader)
        assert marker.exists() and not pid_alive(int(marker.read_text()))
    finally:
        kill_quietly(leader)
        if marker.exists():
            kill_quietly(int(marker.read_text()))


# =============================================================================
# (C) conf8: restart recovery signals only on a start-time match
# =============================================================================

_OLD_START = "Mon Jan  5 09:00:00 2026"

_DEAD_LEADER = r'''
import os, sys, time
# A stranger's {what} whose first process exits while a member lives on.
r, w = os.pipe()
leader = os.fork()
if leader == 0:
    os.{call}
    member = os.fork()
    if member == 0:
        os.close(r); os.close(w)
        # Let go of the caller's pipes, or its read of them never ends.
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        time.sleep(60)
        os._exit(0)
    os.write(w, ("%d %d\n" % (os.getpid(), member)).encode())
    os._exit(0)
os.close(w)
os.waitpid(leader, 0)
sys.stdout.write(os.read(r, 100).decode())
'''


def _dead_leader(call: str) -> tuple[int, int]:
    out = subprocess.run([sys.executable, "-c", _DEAD_LEADER.replace("{call}", call)
                          .replace("{what}", call)],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    leader, member = out.split()
    return int(leader), int(member)


@pytest.mark.parametrize("call", ["setsid()", "setpgid(0, 0)"])
def test_restart_recovery_never_signals_a_group_whose_first_process_is_gone(call):
    """After a restart the recorded id may belong to a stranger: a session
    or group whose leader has exited (a daemon's fork, a shell pipeline).
    With no start time to compare, nothing matched, so nothing is killed."""
    leader, member = _dead_leader(call)
    try:
        assert not pid_alive(leader) and pid_alive(member)
        assert ws.read_process_start_time(leader) is None
        outcome = ws.reap_leftover_group(pid=leader, pgid=leader, start_time=_OLD_START,
                                         kill_grace_seconds=0.2)
        assert outcome == "leader_gone"
        assert pid_alive(member), "restart recovery killed an unrelated process"
    finally:
        kill_quietly(member)


def test_restart_recovery_never_signals_when_the_start_time_cannot_be_read():
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        outcome = ws.reap_leftover_group(pid=proc.pid, pgid=proc.pid,
                                         start_time=_OLD_START,
                                         read_start_time=lambda pid: None,
                                         kill_grace_seconds=0.2)
        assert outcome == "leader_gone"
        assert proc.poll() is None
        # The control: on a start-time match the leftover is ours and is killed.
        ours = ws.read_process_start_time(proc.pid)
        assert ws.reap_leftover_group(pid=proc.pid, pgid=proc.pid, start_time=ours,
                                      kill_grace_seconds=0.2) in ("killed", "still_running")
        proc.wait(timeout=10)
    finally:
        proc.kill()
        proc.wait()


class _StopReplies:
    """A box whose stop commands answer with canned text."""

    def __init__(self, first: str, second: str = "GONE\n"):
        self.first, self.second = first, second
        self.commands: list[str] = []

    async def run(self, command, *, timeout=None):
        self.commands.append(command)
        if '_hx_sig TERM "$p"' in command:
            return 0, self.first, ""
        return 0, self.second, ""


@pytest.mark.parametrize("first", ["１２３\n", "12 34\n", "welcome to the box\n", "-5\n", ""])
async def test_a_remote_stop_signals_only_an_id_it_read_as_plain_digits(first):
    """int() accepts fullwidth digits, signs and spaces; a session id is
    ASCII digits and nothing else. Anything else: no KILL, not confirmed."""
    async def no_sleep(_seconds):
        return None

    box = _StopReplies(first)
    executor = SshExecutor(lambda: None, instance_id="i-r5", session_id=SID, sleep=no_sleep)
    assert await executor._stop_remote(box, "$HOME/x.pid") is False
    assert len(box.commands) == 1


@pytest.mark.parametrize("second,confirmed", [("GONE\n", True), ("ALIVE\n", False),
                                              ("NOT GONE\n", False), ("GONE\nALIVE\n", False)])
async def test_a_remote_stop_is_confirmed_only_by_the_exact_last_line(second, confirmed):
    async def no_sleep(_seconds):
        return None

    box = _StopReplies("4242\n", second)
    executor = SshExecutor(lambda: None, instance_id="i-r5", session_id=SID, sleep=no_sleep)
    assert await executor._stop_remote(box, "$HOME/x.pid") is confirmed
    assert "_hx_sig KILL 4242" in box.commands[1]


# =============================================================================
# (D) conf20: no in-band marker that is a legal path
# =============================================================================

MARKER_NAME = "--manifold-deleted--"


@pytest.mark.parametrize("tracked", [False, True])
async def test_a_file_named_like_the_old_listing_marker_hides_nothing(tmp_path, tracked):
    files = {"README.md": "hi NEEDLE\n", "src/app.py": "NEEDLE = 1\n", "gone.txt": "x\n"}
    root = real(make_git_repo(tmp_path / "repo", files))
    (root / MARKER_NAME).write_text("x\n")
    if tracked:
        git_test(root, "add", "-A")
        git_test(root, "commit", "-q", "-m", "marker")
    os.unlink(root / "gone.txt")         # tracked, deleted from disk: never listed
    local = LocalWorkspaceAdapter(root)
    remote, _ = _remote(root, tmp_path)
    expected = [MARKER_NAME, "README.md", "src/app.py"]
    assert (await local.list_files("**"))[0] == expected
    assert (await remote.list_files("**"))[0] == expected
    for adapter in (local, remote):
        matches, _, _ = await adapter.grep("NEEDLE")
        assert sorted(m[0] for m in matches) == ["README.md", "src/app.py"]


def _newline_name_repo(base: Path) -> Path:
    """`evil\\nsrc/app.py` holds the needle; the real src/app.py does not."""
    root = real(make_git_repo(base / "repo", {"src/app.py": "x = 1\n",
                                               "README.md": "hi NEEDLE\n"}))
    (root / "evil\nsrc").mkdir()
    (root / "evil\nsrc" / "app.py").write_text("NEEDLE planted under another name\n")
    return root


@pytest.mark.parametrize("kind", ["local-rg", "local-python", "remote"])
async def test_a_file_name_with_a_line_break_cannot_forge_a_grep_match(tmp_path, kind):
    """rg and grep print `name NUL line:text NEWLINE`, so a name holding a
    newline read as a match in the file named after it."""
    if kind == "local-rg" and RG is None:
        pytest.skip("ripgrep is not installed")
    root = _newline_name_repo(tmp_path)
    if kind == "remote":
        adapter, _ = _remote(root, tmp_path)
    else:
        adapter = LocalWorkspaceAdapter(root, rg_bin=RG if kind == "local-rg" else None)
    try:
        matches, _, _ = await adapter.grep("NEEDLE")
        incomplete = None
    except ws.SearchIncomplete as exc:
        matches, incomplete = exc.matches, str(exc)
    assert ("src/app.py", 1, "NEEDLE planted under another name") not in matches, matches
    assert ("README.md", 1, "hi NEEDLE") in matches
    if kind == "local-python":
        # The Python engine names each file itself: it searched the odd one too.
        assert ("evil\nsrc/app.py", 1, "NEEDLE planted under another name") in matches
    else:
        # rg and grep were not given it, and the answer says so.
        assert incomplete is not None and "line break" in incomplete, incomplete


# =============================================================================
# Added when the round was finished: the rest of each class
# =============================================================================


# -- (A) the root itself, for a session that already exists --------------------------


@pytest.mark.parametrize("side", SIDES)
async def test_nothing_is_read_from_a_root_that_is_a_git_directory(tmp_path, side):
    """validate_*_root refuses such a root; an adapter that has one anyway
    (a session from before, a root that became a git directory later)
    treats every path in it as inside a git directory."""
    bare, _ = _bare_with_worktree(real(tmp_path))
    ctx, registry, adapter = await _ctx_for(side, bare, tmp_path)
    read = await registry.execute(
        await registry.prepare(tool_call("read_file", {"path": "config"}), ctx), ctx)
    assert read.ok is False and "inside a git directory" in read.text, read.text
    assert TOKEN not in read.text
    for call in (adapter.list_files("**"), adapter.grep("ghp_")):
        with pytest.raises(ws.PathEscape, match="inside a git directory"):
            await call
    with pytest.raises(ws.PathEscape, match="inside a git directory"):
        await adapter.write_text("notes.txt", "x\n")
    for command in ("cat config", "ls", "grep -r ghp_ ."):
        assert_asks(await _shell(registry, ctx, command), command)


def test_the_root_rule_looks_at_the_root_and_every_folder_above_it(tmp_path):
    above = ws._LOCAL_GIT_RULES["git_dir_at_or_above"]
    repo = real(make_git_repo(tmp_path / "repo", {"src/a.py": "x\n"}))
    assert above(str(repo)) is None and above(str(repo / "src")) is None
    assert above(str(repo / ".git")) == str(repo / ".git")
    assert above(str(repo / ".git" / "hooks")) == str(repo / ".git")
    odd = tmp_path / "a" / ".GIT" / "b"                  # the name, in any case
    odd.mkdir(parents=True)
    assert above(str(odd)) == str(tmp_path / "a" / ".GIT")


async def test_a_box_without_python_still_applies_the_root_rule_and_asks_for_walks(tmp_path):
    """The resolver's shell fallback: the git-dir fact covers the root and
    the folders above it, and the walk for a recursive read is "not known",
    which asks."""
    bare, _ = _bare_with_worktree(real(tmp_path) / "box")
    repo = real(make_git_repo(tmp_path / "box" / "repo", {"src/a.py": "x\n"}))
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    with pytest.raises(RootRefused, match="git directory"):
        await ws.validate_remote_root(executor, str(bare), python="no-such-python-xyz",
                                      allowed_roots=(str(real(tmp_path)),))
    assert await ws.validate_remote_root(
        executor, str(repo), python="no-such-python-xyz",
        allowed_roots=(str(real(tmp_path)),)) == str(repo)
    adapter = RemoteGpuWorkspaceAdapter("i-r5", str(repo), executor,
                                        allowed_roots=(str(real(tmp_path)),),
                                        python_bin="no-such-python-xyz")
    paths, starts = await adapter.judge_operands(["src/a.py", ".git/config"],
                                                 recursive=["src"])
    assert paths == [None, ws.OPERAND_GIT_DIR]
    # Not known: never "holds none". Since round 7 its own verdict, so the
    # card says the box cannot check rather than that it found one.
    assert starts == [ws.OPERAND_HOLDS_GIT_DIR_UNCHECKED]


# -- (A) one lookup for the whole jail ---------------------------------------------


async def test_the_jail_judges_every_operand_in_one_round_trip(tmp_path):
    root = _mirror_repo(tmp_path)
    adapter, conn = _remote(root, tmp_path)
    await adapter.judge_operands([])                     # nothing to look up
    assert conn.commands == []
    paths, starts = await adapter.judge_operands(
        ["README.md", "../outside", "vendor/deps.git/config", "src/*.py",
         "link/../README.md", "sub/../README.md"],
        recursive=["src", "vendor", ".", "$HOME"])
    # Round 6: a `..` after a symlink has its own verdict, so the card can
    # say which cause it is.
    assert paths == [None, ws.OPERAND_OUTSIDE, ws.OPERAND_GIT_DIR, ws.OPERAND_UNCLEAR,
                     ws.OPERAND_TWO_READINGS, None]
    assert starts == [None, ws.OPERAND_HOLDS_GIT_DIR, ws.OPERAND_HOLDS_GIT_DIR,
                      ws.OPERAND_UNCLEAR]
    assert len(conn.commands) == 1, conn.commands


def test_the_folders_a_dotdot_steps_out_of():
    assert ws.dotdot_after("/r/a/b.txt") == []
    assert ws.dotdot_after("/r/a/../b") == ["/r/a"]
    assert ws.dotdot_after("/r/a/link/../../x/./..") == ["/r/a/link", "/r/a", "/r/x"]
    assert ws.dotdot_after("/../x") == []                # nothing above "/"


@pytest.mark.parametrize("side", SIDES)
async def test_ordinary_paths_with_dotdot_still_run_unasked(tmp_path, side):
    """The two-readings rule asks only where a `..` steps out of a symlink."""
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    for command, cwd in (("cat ../README.md", "src"), ("cat src/../README.md", None),
                         ("cd src && cat lib/../app.py", None),
                         ("cat link/note.txt", None)):
        assert_free(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))
    for command, cwd in (("cat link/../README.md", None), ("cd link && cat ../x", None)):
        assert_asks(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))


# -- (C) cont1: a command that had already ended keeps its exit code ------------------


async def _until(predicate, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.02)


# Its own process exits at once; the background job ignores TERM, so the
# clean-up after the command takes the whole grace period.
_ENDS_BUT_LEAVES_A_JOB = "trap '' TERM; sleep 40 & echo job=$!; exit 7"


async def _until_only_the_job_is_left(conn, info) -> None:
    """Until the command's own process is gone: the wrapper is now stopping
    the job it left. Not a fixed pause, which a busy computer outlasts."""
    pidfile = conn.home / info.pidfile.removeprefix("$HOME/")
    own = int(pidfile.read_text())
    await _until(lambda: not pid_alive(own))


def _job_pid(chunks: list[str]) -> int:
    text = "".join(chunks)
    return int(text.split("job=", 1)[1].split("\n", 1)[0])


async def test_a_remote_command_that_had_already_ended_keeps_its_exit_code(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    # The wrapper gives the job this long, so the stop below surely comes
    # while it is still waiting.
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID,
                           kill_grace_seconds=30.0)
    infos: list = []
    chunks: list[str] = []
    task = asyncio.ensure_future(executor.run(
        _ENDS_BUT_LEAVES_A_JOB, cwd=str(real(tmp_path)), timeout=60,
        on_start=infos.append, on_output=chunks.append))
    await _until(lambda: "job=" in "".join(chunks) and "\n" in "".join(chunks))
    job = _job_pid(chunks)
    await _until_only_the_job_is_left(conn, infos[0])
    executor._kill_grace = 0.5           # the stop itself need not wait long
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        info = infos[0]
        assert info.ended_before_stop is True
        assert info.exit_code_before_stop == 7
        assert info.stop_confirmed is True
        assert not pid_alive(job)
    finally:
        kill_quietly(job)


async def test_a_remote_command_interrupted_while_running_is_not_called_ended(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID,
                           kill_grace_seconds=1.0)
    infos: list = []
    chunks: list[str] = []
    task = asyncio.ensure_future(executor.run(
        "echo started; sleep 40; exit 7", cwd=str(real(tmp_path)), timeout=60,
        on_start=infos.append, on_output=chunks.append))
    await _until(lambda: "started" in "".join(chunks))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    info = infos[0]
    assert info.ended_before_stop is False and info.exit_code_before_stop is None
    assert info.stop_confirmed is True


async def test_a_host_command_that_had_already_ended_keeps_its_exit_code(tmp_path):
    executor = LocalExecutor(kill_grace_seconds=2.0)
    infos: list = []
    chunks: list[str] = []
    task = asyncio.ensure_future(executor.run(
        _ENDS_BUT_LEAVES_A_JOB, cwd=str(tmp_path), timeout=60,
        on_start=infos.append, on_output=chunks.append))
    await _until(lambda: "job=" in "".join(chunks) and "\n" in "".join(chunks))
    job = _job_pid(chunks)
    await asyncio.sleep(0.5)             # the leftover stop is under way
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        info = infos[0]
        assert info.ended_before_stop is True and info.exit_code_before_stop == 7
        # The stop of what it left carries on by itself and is recorded.
        await _until(lambda: info.stop_confirmed is not None)
        assert info.stop_confirmed is True and not pid_alive(job)
    finally:
        kill_quietly(job)


async def test_run_shell_says_when_an_interrupted_command_had_already_ended(tmp_path):
    root = real(make_git_repo(tmp_path / "repo"))
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID,
                           kill_grace_seconds=2.0)
    adapter = RemoteGpuWorkspaceAdapter("i-r5", str(root), executor,
                                        allowed_roots=(str(real(tmp_path)),))
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu",
                           gated=())
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": _ENDS_BUT_LEAVES_A_JOB}), ctx)
    assert prepared.error is None
    task = asyncio.ensure_future(REMOTE_REGISTRY.execute(prepared, ctx))
    await _until(lambda: "job=" in "".join(recorder.outputs))
    job = _job_pid(recorder.outputs)
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        text = REMOTE_REGISTRY.interrupted_text(prepared)
        assert text is not None and "exit code 7" in text, text
        assert prepared.extra["interrupted_ok"] is False  # its own exit code was 7
        assert "left running in the background was then stopped" in text, text
        assert "while running" not in text
    finally:
        kill_quietly(job)


def test_the_interrupted_sentence_never_claims_more_than_is_known():
    from app.harness.tools import shell as shell_tools
    note = shell_tools.interrupted_note
    info = ws.ProcessInfo(kind="remote", pidfile="x")
    # Nothing special is known: the runtime words it.
    assert note("remote", info) is None and note("host", info) is None
    # No record: only a GPU box proves the command never started.
    assert "did not run" in note("remote", None)
    assert note("host", None) is None and note("docker", None) is None
    # Ended by itself, but the exit code was not seen: no claim.
    info.ended_before_stop = True
    assert note("remote", info) is None
    info.exit_code_before_stop = 0
    assert "whether" in note("remote", info).lower()       # the stop is not confirmed
    info.stop_confirmed = True
    assert "was then stopped" in note("remote", info)
    info.escaped, info.stop_confirmed = True, False
    assert "may still be running" in note("remote", info)
    killed = ws.ProcessInfo(kind="local", pid=1, pgid=1)
    killed.ended_before_stop, killed.exit_code_before_stop = True, -9
    assert "killed by signal 9" in note("host", killed)


def test_a_first_line_cut_off_before_its_newline_is_not_a_nonce(tmp_path):
    """A link that drops in the middle of the nonce: `read` gets part of a
    line and then end of input. The wrapper must not run on that."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID)
    marker = tmp_path / "ran.txt"
    command = executor.wrap(f"echo ran > {marker}", cwd=str(tmp_path), timeout=20,
                            env=None, handle="abc123")
    assert _wrapper_exit(conn, command, b"0123456789abcdef") == 125
    assert not marker.exists()


# -- (D) the listing's separator ---------------------------------------------------


def _filter(mode: str, root: Path, stdin: bytes) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", ws.SEARCH_FILTER_PROGRAM, mode, str(root), "", "",
         str(ws.SEARCH_SKIPPED_EXIT)], input=stdin, capture_output=True, timeout=30)


def test_the_listing_filter_cuts_at_the_empty_record_only(tmp_path):
    for name in ("a.txt", "b.txt", MARKER_NAME):
        (tmp_path / name).write_text("x\n")
    listing = b"git\0a.txt\0" + MARKER_NAME.encode() + b"\0b.txt\0" + b"\0" + b"b.txt\0"
    done = _filter("list", tmp_path, listing)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split(b"\0")[:-1] == [b"a.txt", MARKER_NAME.encode()]
    # No deleted files, and no files at all.
    assert _filter("list", tmp_path, b"git\0a.txt\0\0").stdout == b"a.txt\0"
    assert _filter("list", tmp_path, b"git\0\0").stdout == b""
    # A git listing with no separator was cut short: a failure, not a shorter list.
    cut = _filter("list", tmp_path, b"git\0a.txt\0")
    assert cut.returncode != 0 and cut.stdout == b""


class _SlowSetsid(LocalBashConnection):
    """A box that is slow to start the command's session: the wrapper has
    its nonce, but the pidfile is written only after `delay` seconds."""

    def __init__(self, workdir, delay: float = 1.5):
        super().__init__(workdir)
        shim = self.bin / "setsid"
        real_shim = self.bin / "setsid.real"
        shim.rename(real_shim)
        shim.write_text(f"#!/bin/sh\nsleep {delay}\nexec {real_shim} \"$@\"\n")
        shim.chmod(0o755)


async def test_a_stop_that_comes_before_the_pidfile_exists_still_prevents_the_start(tmp_path):
    """The window after the nonce was sent and before the box wrote the
    pidfile: the stop finds nothing to signal. The command must not start
    afterwards and run on with nobody left to stop it."""
    conn = _SlowSetsid(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID,
                           kill_grace_seconds=0.5)
    marker = tmp_path / "ran.txt"
    infos: list = []
    task = asyncio.ensure_future(executor.run(
        f"echo ran > {marker}; sleep 30", cwd=str(real(tmp_path)), timeout=60,
        on_start=infos.append))
    await _until(lambda: bool(infos))        # the exec request was answered
    await asyncio.sleep(0.3)                 # the nonce is sent; no pidfile yet
    assert not list((conn.home / ".manifold").rglob("*.pid"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Nothing was found to signal, so the stop is not confirmed ...
    assert infos[0].stop_confirmed is False
    # ... and when the box gets round to starting the command, it does not.
    await asyncio.sleep(2.5)
    assert not marker.exists(), "the command ran after it was interrupted"
    leftovers = subprocess.run(["pgrep", "-f", str(marker)], capture_output=True,
                               text=True).stdout.split()
    for pid in leftovers:
        kill_quietly(int(pid))
    assert leftovers == []


async def test_a_stop_leaves_no_cancel_file_behind_after_a_running_command(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r5", session_id=SID,
                           kill_grace_seconds=0.5)
    chunks: list[str] = []
    task = asyncio.ensure_future(executor.run(
        "echo started; sleep 30", cwd=str(real(tmp_path)), timeout=60,
        on_output=chunks.append))
    await _until(lambda: "started" in "".join(chunks))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.3)
    assert list((conn.home / ".manifold").rglob("*.cancel")) == []
    assert list((conn.home / ".manifold").rglob("*.pid")) == []
