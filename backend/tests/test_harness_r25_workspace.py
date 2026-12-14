"""Phase 119, review round 25: the workspace fixes.

confirmed[1]  "Could not look" is its own answer. The shell operand jail
              resolved each operand as an ABSOLUTE path with
              os.path.realpath, which treats every failed lookup as "not a
              symlink". Past PATH_MAX every lookup fails (ENAMETOOLONG), so
              a symlink 1,000 characters deep came back "inside the
              workspace, not a link" while the command, which names the
              same file by a shorter RELATIVE path, followed it out of the
              workspace unasked. The lookup (workspace.PATH_LOOKUP_SOURCE,
              the same text on this machine and on a GPU box) now keeps
              "nothing has that name" apart from "the lookup failed"; a
              failed one is PathFacts.unresolved, which the jail refuses
              and a shell command asks about.
confirmed[2]/[4]  asyncio.wait_for on Python 3.11 drops a cancel that
              arrives just after the awaited call finished, which lost a
              user's interrupt. No wait on a run's path in workspace.py
              goes through it any more.
confirmed[7]  A root that was moved or re-created is refused with the root
              pin's sentence by git too, never blamed on `.git`.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import ast
import asyncio
import errno
import inspect
import os
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness import workspace as ws
from app.harness.runtime import HarnessError
from app.harness.workspace import (
    LocalExecutor,
    LocalWorkspaceAdapter,
    PathEscape,
    RemoteGpuWorkspaceAdapter,
    RootRefused,
    SshExecutor,
    WorkspaceUnavailable,
)
from tests.harness_support import (
    LocalBashConnection,
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    make_tool_context,
    remote_test_adapter,
    tool_call,
    tool_session,
    wait_run_end,
)
from tests.test_harness_r5_workspace import (
    LOCAL_REGISTRY,
    REMOTE_REGISTRY,
    assert_asks,
    assert_free,
)

PATH_MAX = os.pathconf("/", "PC_PATH_MAX")
MOVED = "no longer the folder this session was opened on"
SECRET = "OUTSIDE_SECRET"
SIDES = ["local", "remote"]
LOOKUP = ws._LOCAL_PATH_LOOKUP


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _deep_folders(root: Path, total: int, width: int = 100) -> list[str]:
    """Make nested folders below `root` so the deepest one's absolute path
    is `total` characters long, and return their names. Made one step at a
    time relative to an open folder: an absolute path past PATH_MAX cannot
    be named, which is the whole point."""
    names = []
    left = total - len(str(root))
    index = 0
    while left > 0:
        size = min(width, left - 1)             # "/" + the name
        if left - 1 - size == 1:                # never leave a 0-letter name
            size -= 1
        names.append((f"d{index:02d}" + "x" * size)[:size])
        left -= size + 1
        index += 1
    fd = os.open(root, os.O_RDONLY)
    try:
        for name in names:
            os.mkdir(name, dir_fd=fd)
            deeper = os.open(name, os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = deeper
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return names


def _in_deepest(root: Path, names: list[str], make) -> None:
    """Call make(dir_fd) with the deepest folder open."""
    fd = os.open(root, os.O_RDONLY)
    try:
        for name in names:
            deeper = os.open(name, os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = deeper
        make(fd)
    finally:
        os.close(fd)


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    """(root, outside): a git repository, and a folder beside it holding a
    file no session on the root may read unasked."""
    base = Path(os.path.realpath(tmp_path))
    outside = base / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text(SECRET + "\n")
    root = Path(os.path.realpath(make_git_repo(base / "root", {"a.txt": "x\n"})))
    return root, outside


def _adapter(side: str, root: Path, tmp_path: Path, **kwargs):
    if side == "remote":
        return remote_test_adapter(root, Path(os.path.realpath(tmp_path)))[0]
    return LocalWorkspaceAdapter(root, **kwargs)


async def _tools(side: str, adapter, tmp_path: Path):
    kind = "remote_gpu" if side == "remote" else "local"
    session = tool_session(sandbox="remote" if side == "remote" else "host",
                           workspace_kind=kind)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    return ctx, REMOTE_REGISTRY if side == "remote" else LOCAL_REGISTRY


async def _prepare_shell(registry, ctx, command):
    prepared = await registry.prepare(tool_call("run_shell", {"command": command}), ctx)
    assert prepared.error is None, prepared.error
    return prepared


# =============================================================================
# confirmed[1]: a symlink past PATH_MAX
# =============================================================================


@pytest.mark.parametrize("side", SIDES)
async def test_a_symlink_past_path_max_is_unresolved_never_inside(tmp_path, side):
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: os.symlink(str(outside), "link", dir_fd=fd))
    deep = "/".join(names)
    os.symlink(str(outside), root / "shallow")
    adapter = _adapter(side, root, tmp_path)

    facts = (await adapter._facts([f"{deep}/link/secret.txt"], base=str(root)))[0]
    assert facts.unresolved is not None, facts
    assert "too long" in facts.unresolved.lower()

    verdicts, starts = await adapter.judge_operands(
        ["shallow/secret.txt", f"{deep}/link/secret.txt", f"{deep}/link", "a.txt"],
        recursive=[f"{deep}/link"])
    assert verdicts == [ws.OPERAND_OUTSIDE, ws.OPERAND_UNRESOLVED,
                        ws.OPERAND_UNRESOLVED, None]
    assert starts == [ws.OPERAND_UNRESOLVED]
    # The same through the older entry point.
    assert await adapter.operand_check([f"{deep}/link/secret.txt"]) \
        == [f"{deep}/link/secret.txt"]


@pytest.mark.skipif(PATH_MAX > 2048, reason="one command line cannot name a path past "
                                            "this system's PATH_MAX")
@pytest.mark.parametrize("side", SIDES)
async def test_a_read_only_command_through_a_deep_symlink_asks(tmp_path, side):
    """The finding's own commands, through the real prepare step: each ran
    unasked and printed the file outside the workspace."""
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: os.symlink(str(outside), "link", dir_fd=fd))
    deep = "/".join(names)
    half = len(names) // 2
    first, second = "/".join(names[:half]), "/".join(names[half:])
    adapter = _adapter(side, root, tmp_path)
    ctx, registry = await _tools(side, adapter, tmp_path)
    for command in (f"cat {deep}/link/secret.txt",
                    f"ls {deep}/link",
                    f"cd {deep}/link && cat secret.txt",
                    # no single operand is long: only the joined path is
                    f"cd {first} && cd {second} && cat link/secret.txt",
                    f"cd {first} && cd {second}/link && cat secret.txt",
                    f"grep -rn SECRET {deep}/link"):
        prepared = await _prepare_shell(registry, ctx, command)
        assert_asks(prepared, command[:20] + "...")
        assert any("could not be looked up" in reason for reason in prepared.risk.reasons), \
            prepared.risk.reasons
    # An ordinary command on an ordinary path still runs unasked.
    assert_free(await _prepare_shell(registry, ctx, "cat a.txt"))


@pytest.mark.parametrize("side", SIDES)
async def test_a_symlink_just_under_path_max_is_still_resolved(tmp_path, side):
    """The control: a long but legal path is looked up as before, so the
    link is seen and the verdict is the ordinary "outside"."""
    root, outside = _workspace(tmp_path)
    # ".../link/secret.txt" (16 more characters) must still fit.
    names = _deep_folders(root, PATH_MAX - 60)
    _in_deepest(root, names, lambda fd: (
        os.symlink(str(outside), "link", dir_fd=fd),
        os.close(os.open("plain.txt", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd))))
    deep = "/".join(names)
    adapter = _adapter(side, root, tmp_path)
    verdicts, _ = await adapter.judge_operands(
        [f"{deep}/link/secret.txt", f"{deep}/plain.txt", f"{deep}/missing.txt"])
    assert verdicts == [ws.OPERAND_OUTSIDE, None, None]
    facts = await adapter.resolve_facts(f"{deep}/plain.txt")
    assert facts.exists and facts.is_file and facts.unresolved is None
    assert facts.real == str(root / deep / "plain.txt")
    missing = await adapter.resolve_facts(f"{deep}/missing.txt")
    assert not missing.exists and missing.unresolved is None


@pytest.mark.parametrize("side", SIDES)
async def test_what_else_hid_behind_a_failed_lookup(tmp_path, side):
    """The same collapse hid a `..` that steps out of a symlinked folder
    (the two-readings rule) and a link to the repository's git directory."""
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: (
        os.symlink(str(outside), "link", dir_fd=fd),
        os.symlink(str(root / ".git"), "repo", dir_fd=fd)))
    deep = "/".join(names)
    adapter = _adapter(side, root, tmp_path)
    verdicts, _ = await adapter.judge_operands(
        [f"{deep}/link/../outside/secret.txt", f"{deep}/repo/config"])
    assert verdicts == [ws.OPERAND_UNRESOLVED, ws.OPERAND_UNRESOLVED]


@pytest.mark.parametrize("side", SIDES)
async def test_the_file_tools_refuse_a_path_they_could_not_resolve(tmp_path, side):
    """read_file already refused such a path, but said "does not exist".
    It, a write and a cwd now say what is true: it could not be resolved."""
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: os.symlink(str(outside), "link", dir_fd=fd))
    deep = "/".join(names)
    adapter = _adapter(side, root, tmp_path)
    for attempt in (adapter.resolve(f"{deep}/link/secret.txt"),
                    adapter.read_bytes(f"{deep}/link/secret.txt", max_bytes=100),
                    adapter.resolve(f"{deep}/link/new.txt", for_write=True),
                    adapter.write_text(f"{deep}/link/new.txt", "x\n"),
                    adapter.resolve("a.txt", cwd=f"{deep}/link")):
        with pytest.raises(PathEscape, match="could not be resolved"):
            await attempt
    assert sorted(os.listdir(outside)) == ["secret.txt"]
    ctx, registry = await _tools(side, adapter, tmp_path)
    prepared = await registry.prepare(
        tool_call("read_file", {"path": f"{deep}/link/secret.txt"}), ctx)
    outcome = prepared.error or (await registry.execute(prepared, ctx)).text
    assert "could not be resolved" in outcome and SECRET not in outcome


@pytest.mark.skipif(os.geteuid() == 0, reason="root can search any folder")
@pytest.mark.parametrize("side", SIDES)
async def test_a_folder_that_cannot_be_searched_is_unresolved(tmp_path, side):
    """The same class with another errno: EACCES is "could not look", not
    "nothing there". (In a Docker sandbox the container's root user can
    search a folder this machine's user cannot.)"""
    root, outside = _workspace(tmp_path)
    locked = root / "locked"
    locked.mkdir()
    os.symlink(str(outside), locked / "link")
    locked.chmod(0o000)
    try:
        adapter = _adapter(side, root, tmp_path)
        verdicts, _ = await adapter.judge_operands(["locked/link/secret.txt", "locked"])
        # The folder itself can be looked up; what is in it cannot.
        assert verdicts == [ws.OPERAND_UNRESOLVED, None]
        with pytest.raises(PathEscape, match="could not be resolved .*[Pp]ermission"):
            await adapter.resolve("locked/link/secret.txt")
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize("side", SIDES)
async def test_a_recursive_read_over_a_folder_too_deep_to_list_asks(tmp_path, side):
    """The same class in the walk that looks for a git directory below a
    recursive start: a folder whose absolute path is too long to list was
    skipped as "nothing there", so `grep -r` over a nested clone past
    PATH_MAX read its .git/config unasked."""
    root, _ = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)

    def nested_clone(fd):
        os.mkdir("clone", dir_fd=fd)
        os.mkdir("clone/.git", dir_fd=fd)

    _in_deepest(root, names, nested_clone)
    (root / "plain" / "sub").mkdir(parents=True)
    adapter = _adapter(side, root, tmp_path)
    _, starts = await adapter.judge_operands([], recursive=[names[0], "plain"])
    assert starts == [ws.OPERAND_HOLDS_GIT_DIR_UNKNOWN, None]
    ctx, registry = await _tools(side, adapter, tmp_path)
    prepared = await _prepare_shell(registry, ctx, f"grep -rn url {names[0]}")
    assert_asks(prepared)
    assert any("one could not be listed" in reason for reason in prepared.risk.reasons)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
async def test_a_folder_this_user_may_not_list_is_still_skipped_by_the_walk(tmp_path):
    """Unchanged: the command cannot read such a folder either, so a tree
    holding one (a volume owned by another user) does not ask each time."""
    root, _ = _workspace(tmp_path)
    locked = root / "tree" / "locked"
    locked.mkdir(parents=True)
    locked.chmod(0o000)
    try:
        _, starts = await LocalWorkspaceAdapter(root).judge_operands(
            [], recursive=["tree"])
        assert starts == [None]
    finally:
        locked.chmod(0o755)


def test_the_docker_mount_scan_refuses_a_folder_it_could_not_list(tmp_path):
    """The same class in the scan that finds the git directories the docker
    sandbox mounts read-only: a folder too deep to list was skipped as
    "gone meanwhile", leaving a git directory in it writable to the
    container. A folder really gone is still skipped."""
    root, _ = _workspace(tmp_path)
    assert ws.git_dirs_to_protect(str(root)) == [str(root / ".git")]
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: os.mkdir(".git", dir_fd=fd))
    with pytest.raises(WorkspaceUnavailable, match="cannot look inside .*too long"):
        ws.git_dirs_to_protect(str(root))


async def test_a_symlink_loop_is_unresolved(tmp_path):
    root, _ = _workspace(tmp_path)
    os.symlink("loop-b", root / "loop-a")
    os.symlink("loop-a", root / "loop-b")
    adapter = LocalWorkspaceAdapter(root)
    verdicts, _ = await adapter.judge_operands(["loop-a/x.txt"])
    assert verdicts == [ws.OPERAND_UNRESOLVED]


# -- ordinary paths: the shared lookup agrees with os.path.realpath ---------------------


def _zoo(tmp_path: Path) -> tuple[Path, list[str]]:
    base = Path(os.path.realpath(tmp_path)) / "zoo"
    (base / "dir" / "sub").mkdir(parents=True)
    (base / "dir" / "file.txt").write_text("x\n")
    (base / "other").mkdir()
    os.symlink("dir", base / "rel-link")
    os.symlink(str(base / "other"), base / "abs-link")
    os.symlink("rel-link/sub", base / "link-to-link")
    os.symlink("../zoo/dir/file.txt", base / "dotdot-link")
    os.symlink("nowhere/at-all", base / "dangling")
    os.symlink(str(base / "missing-target"), base / "dangling-abs")
    os.symlink("dir/file.txt", base / "file-link")
    paths = [
        "", "dir", "dir/", "dir/file.txt", "dir/sub/..", "dir/./sub/../file.txt",
        "rel-link", "rel-link/file.txt", "rel-link/sub/../..", "abs-link", "abs-link/..",
        "link-to-link", "link-to-link/..", "dotdot-link", "file-link",
        "dangling", "dangling/below", "dangling-abs", "dangling-abs/below",
        "missing", "missing/below/more", "missing/../dir/file.txt",
        "missing/../rel-link/sub", "dir/file.txt/below", "file-link/below",
        "../zoo/dir", "../../../../../../../../../../../../../..", "dir//sub///",
    ]
    return base, [str(base / p) if p else str(base) for p in paths] + ["/", "//", "/..", "/tmp"]


def test_the_lookup_agrees_with_realpath_on_ordinary_paths(tmp_path):
    """Existing paths, missing ones, links of every kind: the same real
    path os.path.realpath gives, and the same facts lstat and stat give.
    None of them is unresolved."""
    base, paths = _zoo(tmp_path)
    for path in paths:
        real, exists, is_link, is_dir, is_file, unresolved = LOOKUP["path_lookup"](path)
        assert real == os.path.realpath(path), path
        assert exists == os.path.lexists(path), path
        assert is_link == os.path.islink(path), path
        assert is_dir == os.path.isdir(path), path
        assert is_file == os.path.isfile(path), path
        assert unresolved is None, (path, unresolved)
    # A relative path is taken from the current folder, as realpath takes it.
    here = os.getcwd()
    os.chdir(base)
    try:
        assert LOOKUP["real_path"]("rel-link/sub") == (str(base / "dir" / "sub"), None)
    finally:
        os.chdir(here)


def test_a_lookup_that_fails_is_never_called_missing(tmp_path, monkeypatch):
    """Only "nothing has that name" (ENOENT, ENOTDIR) is an answer. Every
    other failure, whatever its errno, is `unresolved` with the system's
    words for it."""
    base, _ = _zoo(tmp_path)
    real_lstat = os.lstat

    def failing(code):
        def lstat(path, *args, **kwargs):
            if str(path).endswith("/dir"):
                raise OSError(code, os.strerror(code))
            return real_lstat(path, *args, **kwargs)
        return lstat

    for code in (errno.ENAMETOOLONG, errno.EACCES, errno.ELOOP, errno.EIO, errno.ESTALE):
        monkeypatch.setattr(os, "lstat", failing(code))
        _, why = LOOKUP["real_path"](str(base / "dir" / "file.txt"))
        assert why == os.strerror(code), (code, why)
    for code in (errno.ENOENT, errno.ENOTDIR):
        monkeypatch.setattr(os, "lstat", failing(code))
        real, why = LOOKUP["real_path"](str(base / "dir" / "file.txt"))
        assert (real, why) == (str(base / "dir" / "file.txt"), None)


def test_the_lookup_source_is_plain_python_36():
    """It runs under whatever python3 a GPU box has (3.6 and later)."""
    ast.parse(ws.PATH_LOOKUP_SOURCE, feature_version=(3, 6))
    assert "strict" not in ws.PATH_LOOKUP_SOURCE      # realpath(strict=) is 3.10+
    script = ws.remote_resolve_script(["/tmp"], root="/")
    assert "def path_lookup" in script and "os.path.realpath(" not in script


# -- the wire format, and a box without python3 -----------------------------------------


def test_the_resolver_answer_carries_the_reason_and_old_rows_still_parse():
    row = ["/r/a", True, False, False, True, "", "", None]
    old = ws._parse_resolve_output(b"J" + ws.json.dumps([row]).encode(), ["/r/a"])[0]
    assert old.unresolved is None and old.real == "/r/a" and old.is_file
    for sent, expected in ((None, None), ("File name too long", "File name too long"),
                           ("", "the lookup failed"), (True, "True")):
        facts = ws._parse_resolve_output(
            b"J" + ws.json.dumps([row + [sent]]).encode(), ["/r/a"])[0]
        assert facts.unresolved == expected, sent
    fallback = ws._parse_resolve_output(b"N/r/a\x001001\x00\x00/r/b\x0000001\x00\x00",
                                        ["/r/a", "/r/b"], root="/r")
    assert fallback[0].unresolved is None
    assert fallback[1].unresolved == ws.LOOKUP_UNCHECKED


async def test_a_box_without_python_believes_only_what_the_kernel_confirms(tmp_path):
    """The shell fallback (`realpath -m`) skips a failed lookup too. It is
    believed only when the kernel reaches the same file by the path asked
    and by its answer; otherwise the path is unresolved (missing or failed:
    the shell cannot tell which)."""
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    _in_deepest(root, names, lambda fd: os.symlink(str(outside), "link", dir_fd=fd))
    deep = "/".join(names)
    os.symlink(str(outside), root / "shallow")
    os.symlink("a.txt", root / "inside-link")
    conn = LocalBashConnection(Path(os.path.realpath(tmp_path)) / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r25", session_id="hs_r25ws")
    adapter = RemoteGpuWorkspaceAdapter("i-r25", str(root), executor,
                                        allowed_roots=(os.path.realpath(tmp_path),),
                                        python_bin="no-such-python-xyz")
    verdicts, _ = await adapter.judge_operands(
        ["a.txt", "inside-link", ".", "shallow/secret.txt",
         f"{deep}/link/secret.txt", "missing.txt"])
    # Review round 26, confirmed[1]: the fallback cannot read where a link's
    # target leads (through /proc/self/cwd, say), so it believes no path
    # that follows a symlink. `inside-link` and `shallow/secret.txt` were
    # None and "outside" here before that round; both are unresolved now,
    # and the file tools refuse them (asking either way for `shallow`).
    assert verdicts == [None, ws.OPERAND_UNRESOLVED, None, ws.OPERAND_UNRESOLVED,
                        ws.OPERAND_UNRESOLVED, ws.OPERAND_UNRESOLVED]
    with pytest.raises(PathEscape, match="passes through a symlink"):
        await adapter.resolve("inside-link")
    assert await adapter.resolve("a.txt") == str(root / "a.txt")
    with pytest.raises(PathEscape, match="no python3 to tell which"):
        await adapter.resolve("missing.txt")
    with pytest.raises(RootRefused, match="could not be resolved on the instance"):
        await ws.validate_remote_root(executor, str(root / "nope"),
                                      python="no-such-python-xyz",
                                      allowed_roots=(os.path.realpath(tmp_path),))


async def test_a_remote_root_that_cannot_be_resolved_is_refused(tmp_path):
    root, outside = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX + 40)
    conn = LocalBashConnection(Path(os.path.realpath(tmp_path)) / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r25", session_id="hs_r25ws")
    allowed = (os.path.realpath(tmp_path),)
    with pytest.raises(RootRefused, match="could not be resolved on the instance"):
        await ws.validate_remote_root(executor, str(root / "/".join(names)),
                                      allowed_roots=allowed)
    # A missing root keeps its own answer; an ordinary one is accepted.
    with pytest.raises(RootRefused, match="does not exist on the instance"):
        await ws.validate_remote_root(executor, str(root / "nope"), allowed_roots=allowed)
    assert await ws.validate_remote_root(executor, str(root), allowed_roots=allowed) \
        == str(root)


# =============================================================================
# confirmed[2] / confirmed[4]: a cancel is never lost in a wait
# =============================================================================


async def _cancel_just_after(start_wait, finish, steps: int):
    """Run `start_wait()` in a task, let the thing it waits for finish
    (`finish()`), and cancel the task `steps` loop steps later: the window
    in which asyncio.wait_for on Python 3.11 returns normally and drops the
    cancel. Returns the task, finished."""
    loop = asyncio.get_running_loop()

    async def run():
        await start_wait()
        await asyncio.sleep(0.05)       # the run carrying on, were the cancel lost
        return "ran to the end"

    task = asyncio.ensure_future(run())
    await asyncio.sleep(0.01)           # the task is now inside the wait

    def later(left):
        if left:
            loop.call_soon(later, left - 1)
        else:
            task.cancel()

    finish()
    later(steps)
    await asyncio.wait({task})
    return task


class _Proc:
    """Just enough of a subprocess for the waits under test."""

    returncode = None

    def __init__(self):
        self.done = asyncio.get_running_loop().create_future()

    async def communicate(self):
        return await self.done, b""

    def kill(self):
        pass


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("site", ["within", "settle", "leader", "channel", "ps"])
async def test_a_cancel_just_after_the_wait_finished_is_not_lost(monkeypatch, site, steps):
    loop = asyncio.get_running_loop()
    waited = loop.create_future()
    finish = lambda: waited.set_result(None)        # noqa: E731
    if site == "within":
        start = lambda: ws._within(waited, 20)      # noqa: E731
    elif site == "settle":
        start = lambda: LocalExecutor._settle(waited, [])       # noqa: E731
    elif site == "leader":
        # The readers reached EOF first; the wait is then for the exit.
        readers = loop.create_future()
        readers.set_result(None)
        start = lambda: LocalExecutor._until_leader_exits(     # noqa: E731
            _Proc(), waited, readers, 20)
    elif site == "channel":
        end = ws._EndLine("nonce", None)
        end.seen.set()                  # the end line is in: the settle wait
        start = lambda: SshExecutor._until_finished(waited, end, 20)   # noqa: E731
    else:
        proc = _Proc()

        async def fake_exec(*_args, **_kwargs):
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        start = lambda: ws._start_time_async(4242)  # noqa: E731
        finish = lambda: proc.done.set_result(b"Mon Jan  1 00:00:00 2026\n")   # noqa: E731
    task = await _cancel_just_after(start, finish, steps)
    assert task.cancelled(), f"the cancel was lost: the task {task.result()!r}"


def test_no_wait_in_the_workspace_module_goes_through_wait_for():
    """The class, not the sites: asyncio.wait_for is not called anywhere in
    workspace.py (every wait there can sit on a run's path)."""
    tree = ast.parse(inspect.getsource(ws))
    calls = [node.lineno for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "wait_for"]
    assert calls == []


async def test_the_waits_keep_their_timeout_behaviour(monkeypatch):
    loop = asyncio.get_running_loop()
    # Finished in time: no error. Already finished: even with no time left.
    done = loop.create_future()
    done.set_result("x")
    await ws._within(done, 5)
    await ws._within(done, 0)
    # Out of time: TimeoutError, and what was waited for is left running.
    pending = loop.create_future()
    for seconds in (0, 0.01):
        with pytest.raises(asyncio.TimeoutError):
            await ws._within(pending, seconds)
        assert not pending.done()
    # Its own failure is raised, a TimeoutError of its own included.
    for error in (ValueError("reader failed"), asyncio.TimeoutError()):
        failed = loop.create_future()
        failed.set_exception(error)
        with pytest.raises(type(error)):
            await ws._within(failed, 5)
    # Finished in the very loop step the time ran out: finished, as with
    # wait_for (the timeout's own cancel has already been sent by then).
    close = loop.create_future()
    real_timeout = asyncio.timeout

    class _FiresAsItFinishes:
        def __init__(self, seconds):
            self._inner = real_timeout(seconds)

        async def __aenter__(self):
            await self._inner.__aenter__()
            loop.call_soon(close.set_result, None)
            loop.call_soon(self._inner.reschedule, loop.time() - 1)
            return self._inner

        async def __aexit__(self, *exc):
            return await self._inner.__aexit__(*exc)

    monkeypatch.setattr(asyncio, "timeout", _FiresAsItFinishes)
    await ws._within(close, 5)
    monkeypatch.setattr(asyncio, "timeout", real_timeout)
    # A cancel during the wait leaves it running too.
    waiter = asyncio.ensure_future(ws._within(pending, 5))
    await asyncio.sleep(0.01)
    waiter.cancel()
    await asyncio.wait({waiter})
    assert waiter.cancelled() and not pending.done()

    # _settle: True at EOF; False, with the readers abandoned, at the bound.
    monkeypatch.setattr(ws, "OUTPUT_SETTLE_SECONDS", 0.05)
    assert await LocalExecutor._settle(done, []) is True
    part = asyncio.ensure_future(asyncio.sleep(30))
    assert await LocalExecutor._settle(pending, [part]) is False
    await asyncio.wait({part})
    assert part.cancelled() and not pending.done()
    # The channel's settle: True (still held) at the bound, False when done.
    end = ws._EndLine("nonce", None)
    end.seen.set()
    assert await SshExecutor._until_finished(pending, end, 5) is True
    assert await SshExecutor._until_finished(done, end, 5) is False
    # The exit wait raises TimeoutError when the clock runs out.
    with pytest.raises(asyncio.TimeoutError):
        await LocalExecutor._until_leader_exits(_Proc(), pending, done, 0.05)
    await LocalExecutor._until_leader_exits(_Proc(), done, done, 0.05)
    pending.cancel()


async def test_the_start_time_probe_still_answers_and_still_gives_up(monkeypatch):
    assert await ws._start_time_async(os.getpid())      # the real `ps`
    proc = _Proc()
    killed = []
    proc.kill = lambda: killed.append(True)

    async def fake_exec(*_args, **_kwargs):
        return proc

    real_timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "timeout", lambda _seconds: real_timeout(0.05))
    assert await ws._start_time_async(4242) is None     # `ps` hung: unknown
    assert killed == [True]
    proc.done.cancel()


# =============================================================================
# confirmed[7]: a moved root is never blamed on .git
# =============================================================================


def _recreate_empty(root: Path) -> None:
    os.rename(root, root.with_name(root.name + ".old"))
    root.mkdir()


async def test_git_on_a_re_created_root_gives_the_pin_sentence(tmp_path):
    base = Path(os.path.realpath(tmp_path))
    root = Path(make_git_repo(base / "P" / "proj", {"notes.txt": "hello\n"}))
    adapter = LocalWorkspaceAdapter(root)
    assert (await adapter.git(["status", "--porcelain"])).exit_code == 0
    assert await ck.checkpoint_support(adapter) == (True, None)
    _recreate_empty(root)
    for attempt in (adapter.git(["status", "--porcelain"]), adapter.verify_git_pin(),
                    ck.checkpoint_support(adapter)):
        with pytest.raises(WorkspaceUnavailable, match=MOVED) as caught:
            await attempt
        assert ".git" not in str(caught.value)
    # The folder back: everything works again, as the sentence says.
    os.rmdir(root)
    os.rename(root.with_name("proj.old"), root)
    assert (await adapter.git(["status", "--porcelain"])).exit_code == 0
    assert await ck.checkpoint_support(adapter) == (True, None)


async def test_a_changed_git_entry_in_the_same_root_is_still_blamed_on_git(tmp_path):
    """The other half stays as it was: the root is the pinned folder and
    only its `.git` was replaced."""
    base = Path(os.path.realpath(tmp_path))
    root = Path(make_git_repo(base / "P" / "proj", {"notes.txt": "hello\n"}))
    adapter = LocalWorkspaceAdapter(root)
    await adapter.git_pin()
    os.rename(root / ".git", root / "git.moved")
    with pytest.raises(ws.GitPinBroken, match="no longer leads"):
        await adapter.git(["status"])
    ok, reason = await ck.checkpoint_support(adapter)
    assert not ok and "no longer leads" in reason


async def test_a_session_with_no_repository_is_not_affected(tmp_path):
    """No repository, so nothing is read from `.git` by name: git answers
    "not a git repository" as before, whatever happened to the root."""
    base = Path(os.path.realpath(tmp_path))
    root = base / "P" / "plain"
    root.mkdir(parents=True)
    adapter = LocalWorkspaceAdapter(root)
    assert (await adapter.git(["status"])).exit_code == 128
    _recreate_empty(root)
    result = await adapter.git(["status"])
    assert result.exit_code == 128 and "not a git repository" in result.stderr
    assert (await adapter.verify_git_pin()).work_tree is None


async def test_git_tools_and_rollback_on_a_re_created_root_say_the_root_moved(tmp_path):
    """Through the runtime: git_status in a run, and POST .../rollback."""
    base = Path(os.path.realpath(tmp_path))
    root = base / "P" / "proj"
    make_git_repo(root, {"notes.txt": "hello\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "a.txt", "content": "a\n"})]),
        Reply(content="ok1"),
        Reply(tool_calls=[call("git_status", {})]), Reply(content="ok2"),
    ])
    rt = build_runtime(base, model, local_roots=(str(base / "P"),), local_sandbox="host",
                       gated_classes=())
    try:
        view = await rt.create_session({"model": "m", "workspace_kind": "local",
                                        "workspace_root": str(root)},
                                       principal="admin", role="admin")
        sid = view["id"]
        await rt.send_message(sid, "one", principal="admin", role="admin")
        assert (await wait_run_end(rt, sid))["status"] == "completed"
        checkpoints = rt.db.list_harness_checkpoints(sid)
        assert checkpoints
        _recreate_empty(root)
        with pytest.raises(HarnessError) as caught:
            await rt.rollback(sid, checkpoints[0]["id"], principal="admin", role="admin")
        assert caught.value.status == 409
        assert MOVED in str(caught.value) and "no longer leads" not in str(caught.value)
        await rt.send_message(sid, "two", principal="admin", role="admin")
        await wait_run_end(rt, sid)
        tool_texts = [m["content"] for m in model.payloads[-1]["messages"]
                      if m.get("role") == "tool"]
        assert MOVED in tool_texts[-1] and "no longer leads" not in tool_texts[-1]
        assert os.listdir(root) == []
    finally:
        await rt.stop()
        rt.db.close()
