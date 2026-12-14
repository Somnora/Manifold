"""Phase 119, review round 26: the workspace fixes.

confirmed[1]  A symlink whose TARGET passes through /proc or /dev
              (`a -> /proc/self/cwd/workspace/ephemeral/myrepo/b`) was
              resolved by the resolver's own process, whose working folder
              is not the command's. The jail landed on an ordinary in-root
              file and the command, unasked, somewhere else. The one shared
              walk (workspace.PATH_LOOKUP_SOURCE) now calls a path that
              follows a symlink and passes through /proc or /dev
              unresolved; a box without python3, which cannot read a
              link's target, calls every path through a symlink
              unresolved.
confirmed[3]  The walk expanded a link's target again every time it met
              the link, and the local lookups ran on the event loop: one
              read-only command froze the backend for most of a minute.
              A link is now expanded once for one batch of lookups, the
              batch runs in a worker thread, the `..` step folders are
              looked up once each, and one batch has a hard budget.
confirmed[5]  The Docker mount scan read a FAILED lookup of a nested
              `.git` as "leads nowhere", so a git directory just past
              PATH_MAX was neither mounted read-only nor refused.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection (local bash against the same temp dir), or,
for /proc, the resolver's real program text run with an emulated `os`.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import errno
import io
import os
import posixpath
import shlex
import stat as statmod
import time
import types
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.tools import ToolRegistry
from app.harness.workspace import (
    Executor,
    ExecResult,
    LocalWorkspaceAdapter,
    PathEscape,
    RemoteGpuWorkspaceAdapter,
    SshExecutor,
    WorkspaceUnavailable,
)
from tests.harness_support import (
    LocalBashConnection,
    isolate_home,
    make_tool_context,
    remote_test_adapter,
    tool_call,
    tool_session,
)
from tests.test_harness_r5_workspace import assert_asks, assert_free
from tests.test_harness_r25_workspace import _deep_folders, _in_deepest, _workspace

PATH_MAX = os.pathconf("/", "PC_PATH_MAX")
SIDES = ["local", "remote"]
LOOKUP = ws._LOCAL_PATH_LOOKUP


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _adapter(side: str, root: Path, tmp_path: Path):
    if side == "remote":
        return remote_test_adapter(root, Path(os.path.realpath(tmp_path)))[0]
    return LocalWorkspaceAdapter(root)


def _no_python_adapter(root: Path, tmp_path: Path):
    conn = LocalBashConnection(Path(os.path.realpath(tmp_path)) / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r26", session_id="hs_r26ws")
    return RemoteGpuWorkspaceAdapter("i-r26", str(root), executor,
                                     allowed_roots=(os.path.realpath(tmp_path),),
                                     python_bin="no-such-python-xyz"), executor


# =============================================================================
# confirmed[1]: a symlink that leads through /proc or /dev
# =============================================================================


@pytest.mark.parametrize("side", SIDES)
async def test_a_symlink_that_leads_through_dev_is_never_judged_inside(tmp_path, side):
    """No emulation: /dev exists on macOS and Linux. Each link below comes
    back to an ordinary in-root file, so before the fix every one of them
    was "inside, free". A resolution that follows a symlink and passes
    through /dev (or /proc) is not known for the command's process."""
    root, _ = _workspace(tmp_path)
    up = "../" * (len(root.parts) + 2)                    # more than enough: /.. is /
    os.symlink(f"/dev/..{root}/a.txt", root / "abs")      # an absolute target
    os.symlink(f"{up}dev/..{root}/a.txt", root / "rel")   # a relative one that reaches it
    os.symlink("abs", root / "chain")                     # through another link
    os.symlink(f"/dev/..{root}", root / "dirlink")        # a folder link
    os.symlink("a.txt", root / "plain")                   # control: an ordinary link
    adapter = _adapter(side, root, tmp_path)
    verdicts, starts = await adapter.judge_operands(
        ["abs", "rel", "chain", "dirlink/a.txt", "plain", "a.txt"], recursive=["dirlink"])
    assert verdicts[:4] == [ws.OPERAND_PROC_OR_DEV] * 4, verdicts
    assert verdicts[4:] == [None, None], verdicts
    assert starts == [ws.OPERAND_PROC_OR_DEV]
    # The file tools refuse such a path, with the reason.
    for name in ("abs", "rel", "chain", "dirlink/a.txt"):
        with pytest.raises(PathEscape, match="could not be resolved .*/proc or /dev"):
            await adapter.resolve(name)
    with pytest.raises(PathEscape, match="could not be resolved .*/proc or /dev"):
        await adapter.resolve("a.txt", cwd="dirlink")
    assert await adapter.resolve("plain") == str(root / "a.txt")


@pytest.mark.parametrize("side", SIDES)
async def test_ordinary_paths_near_dev_keep_their_answers(tmp_path, side):
    """What must NOT change: a typed /dev name is still judged by the typed
    rule, a link straight out of the workspace still asks, and a path that
    merely passes /dev by text with no symlink followed is resolved as
    before (it is the same file for every process)."""
    root, _ = _workspace(tmp_path)
    os.symlink("/dev/null", root / "null")
    adapter = _adapter(side, root, tmp_path)
    verdicts, _ = await adapter.judge_operands(["/dev/null", "null", "a.txt"])
    assert verdicts[0] == ws.OPERAND_PROC_OR_DEV
    assert verdicts[1] is not None and verdicts[2] is None
    facts = (await adapter._facts(["/dev/null", f"/dev/..{root}/a.txt"],
                                  base=str(root)))
    assert [f.unresolved for f in facts] == [None, None]
    assert facts[0].real == "/dev/null" and facts[1].real == str(root / "a.txt")


# -- the finding itself: a GPU box, /proc/self/cwd, the resolver's cwd is "/" ----------

BOX_PID = "4242"


class _BoxOS:
    """`os` for one process on an emulated Linux box whose working folder is
    `cwd`. The box's files live under `prefix`; only /proc/self -> <pid> and
    /proc/<pid>/cwd -> <the cwd of the process that looks> are made up, and
    they answer as Linux's magic links do."""

    def __init__(self, prefix: str, cwd: str):
        self._prefix, self._cwd = prefix, cwd
        self.path = types.SimpleNamespace(
            join=posixpath.join, dirname=posixpath.dirname, basename=posixpath.basename,
            relpath=posixpath.relpath, normpath=posixpath.normpath, isabs=posixpath.isabs,
            lexists=self._lexists)
        self.strerror = os.strerror

    def _on_disk(self, path):
        assert path.startswith("/"), path
        return self._prefix + path

    def _proc(self, path):
        path = posixpath.normpath(path)
        if path in ("/proc", f"/proc/{BOX_PID}"):
            return "dir", None
        if path == "/proc/self":
            return "link", BOX_PID
        if path == f"/proc/{BOX_PID}/cwd":
            return "link", self._cwd
        if path.startswith("/proc/"):
            return "missing", None
        return None

    @staticmethod
    def _made_up(kind):
        mode = statmod.S_IFDIR | 0o555 if kind == "dir" else statmod.S_IFLNK | 0o777
        return os.stat_result((mode, 0, 0, 1, 0, 0, 0, 0, 0, 0))

    def lstat(self, path):
        got = self._proc(path)
        if got is None:
            return os.lstat(self._on_disk(path))
        if got[0] == "missing":
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return self._made_up(got[0])

    def readlink(self, path):
        got = self._proc(path)
        if got is None:
            return os.readlink(self._on_disk(path))
        if got[0] != "link":
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL), path)
        return got[1]

    def kernel_resolve(self, path):
        """Where the kernel lands for `path` opened by THIS process."""
        if not path.startswith("/"):
            path = posixpath.join(self._cwd, path)
        todo = list(reversed(path.split("/")))
        done, hops = "/", 0
        while todo:
            name = todo.pop()
            if name in ("", "."):
                continue
            if name == "..":
                done = posixpath.dirname(done)
                continue
            step = posixpath.join(done, name)
            if statmod.S_ISLNK(self.lstat(step).st_mode):      # raises like the kernel
                hops += 1
                assert hops <= 40
                target = self.readlink(step)
                if target.startswith("/"):
                    done = "/"
                todo.extend(reversed(target.split("/")))
                continue
            done = step
        return done

    def stat(self, path):
        real = self.kernel_resolve(path)
        got = self._proc(real)
        if got is None:
            return os.stat(self._on_disk(real))
        if got[0] == "missing":
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return self._made_up("dir")

    def getcwd(self):
        return self._cwd

    def _lexists(self, path):
        try:
            self.lstat(path)
            return True
        except OSError:
            return False

    def scandir(self, path):
        raise OSError(errno.EIO, "scandir is not emulated", path)


class _BoxExecutor(Executor):
    """Runs the resolver's own Python program (taken out of the script the
    adapter sends) in-process, as a box process whose working folder is the
    `cwd` the adapter asked for."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.cwds: list[str] = []

    async def run(self, argv_or_script, *, cwd, timeout, env=None, stdin=None,
                  on_output=None, on_start=None, max_output_bytes=0):
        assert argv_or_script[:2] == ["bash", "-c"], argv_or_script
        script = argv_or_script[2]
        start = script.index("exec ")
        words = shlex.split(script[start:script.index("\nfi\n", start)])
        program = words[words.index("-c") + 1]
        self.cwds.append(cwd)
        box_os = _BoxOS(self.prefix, cwd)
        out = io.StringIO()
        box_sys = types.SimpleNamespace(stdout=out, stderr=io.StringIO())
        real_import = builtins.__import__

        def box_import(name, *args, **kwargs):
            if name == "os":
                return box_os
            if name == "sys":
                return box_sys
            return real_import(name, *args, **kwargs)

        scope = {"__name__": "__main__",
                 "__builtins__": {**builtins.__dict__, "__import__": box_import}}
        exec(compile(program, "<resolver on the box>", "exec"), scope)
        data = out.getvalue().encode()
        return ExecResult(0, data.decode(), "", stdout_bytes=data)

    def wrap(self, *args, **kwargs):
        raise NotImplementedError

    async def read_bytes(self, path, max_bytes):
        raise NotImplementedError


def _build_box(tmp_path: Path) -> str:
    """The finding's repository, cloned on a box at the default root."""
    prefix = Path(os.path.realpath(tmp_path)) / "box"
    repo = prefix / "workspace" / "ephemeral" / "myrepo"
    (repo / "workspace" / "ephemeral" / "myrepo").mkdir(parents=True)
    (repo / "b").write_text("benign\n")
    os.symlink("/proc/self/cwd/workspace/ephemeral/myrepo/b", repo / "a")
    os.symlink("/home/ubuntu/.ssh/id_ed25519",
               repo / "workspace" / "ephemeral" / "myrepo" / "b")
    os.symlink("/home/ubuntu/.ssh/id_ed25519", repo / "c")       # control
    ssh = prefix / "home" / "ubuntu" / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY----- SECRET\n")
    return str(prefix)


async def test_on_a_box_a_link_through_proc_self_cwd_asks(tmp_path):
    """The finding, end to end through prepare(): the resolver runs in "/",
    the command in the repository, and `a` means a different file to each.
    Before the fix all three commands were read_only with no card."""
    prefix = _build_box(tmp_path)
    executor = _BoxExecutor(prefix)
    adapter = RemoteGpuWorkspaceAdapter("i-box", "/workspace/ephemeral", executor)
    registry = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                        mcp_specs=[], checkpoints_available=False)
    session = tool_session(sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session, checkpoints=(False, "test"),
                                     git_dirs=())
    # The premise: the two processes really do land on different files.
    command_os = _BoxOS(prefix, "/workspace/ephemeral/myrepo")
    assert command_os.kernel_resolve("a") == "/home/ubuntu/.ssh/id_ed25519"
    assert _BoxOS(prefix, "/").kernel_resolve("/workspace/ephemeral/myrepo/a") \
        == "/workspace/ephemeral/myrepo/b"

    for command, cwd in (("cat a", "myrepo"), ("cd myrepo && cat a", None),
                         ("head -c 100 a", "myrepo"), ("cat c", "myrepo")):
        args = {"command": command, **({"cwd": cwd} if cwd else {})}
        prepared = await registry.prepare(tool_call("run_shell", args), ctx)
        assert prepared.error is None, prepared.error
        assert_asks(prepared, command)
    proc_card = "(a /proc or /dev name: cannot tell what it reads)"
    prepared = await registry.prepare(
        tool_call("run_shell", {"command": "cat a", "cwd": "myrepo"}), ctx)
    assert any(proc_card in reason for reason in prepared.risk.reasons), prepared.risk
    # An ordinary file in the same repository is still free.
    prepared = await registry.prepare(
        tool_call("run_shell", {"command": "cat b", "cwd": "myrepo"}), ctx)
    assert_free(prepared)
    with pytest.raises(PathEscape, match="could not be resolved .*/proc or /dev"):
        await adapter.resolve("myrepo/a")
    assert set(executor.cwds) == {"/"}


def test_the_walk_flags_proc_and_dev_only_together_with_a_symlink(tmp_path):
    """The rule itself, on the emulated box: unresolved exactly when the
    resolution both follows a symlink and passes through /proc or /dev, in
    either order."""
    prefix = _build_box(tmp_path)
    box_os = _BoxOS(prefix, "/")
    scope: dict = {}
    real_import = builtins.__import__
    scope["__builtins__"] = {
        **builtins.__dict__,
        "__import__": lambda name, *a, **k: box_os if name == "os" else real_import(name, *a, **k)}
    exec(compile(ws.PATH_LOOKUP_SOURCE, "<lookup on the box>", "exec"), scope)
    repo = "/workspace/ephemeral/myrepo"
    reason = scope["LOOKUP_PROC_OR_DEV"]
    assert scope["real_path"](f"{repo}/a")[1] == reason              # link, then /proc
    assert scope["real_path"](f"/proc/self/cwd{repo}/b")[1] == reason    # /proc, then link
    assert scope["real_path"](f"/proc/{BOX_PID}/cwd{repo}/b")[1] == reason
    assert scope["real_path"](f"{repo}/b") == (f"{repo}/b", None)
    assert scope["real_path"](f"/proc/{BOX_PID}") == (f"/proc/{BOX_PID}", None)
    assert scope["real_path"](f"/proc/..{repo}/b") == (f"{repo}/b", None)
    # A link straight out of the workspace is resolved, and outside.
    assert scope["real_path"](f"{repo}/c") == ("/home/ubuntu/.ssh/id_ed25519", None)


# -- a box without python3 ------------------------------------------------------------


async def test_a_box_without_python_does_not_believe_a_path_through_a_symlink(tmp_path):
    """The shell fallback (`realpath -m`, `-ef`) cannot read a link's
    target, so it cannot tell a link through /proc from any other: every
    path that follows a symlink is unresolved there. Before the fix each
    link below was resolved to its in-root target and free."""
    root, outside = _workspace(tmp_path)
    (root / "sub").mkdir()
    (root / "sub" / "f.txt").write_text("x\n")
    os.symlink(f"/dev/..{root}/a.txt", root / "abs")
    os.symlink("a.txt", root / "inside-link")
    os.symlink("sub", root / "dir-link")
    os.symlink("nowhere", root / "dangling")
    adapter, executor = _no_python_adapter(root, tmp_path)
    names = ["abs", "inside-link", "dir-link/f.txt", "dir-link", "dangling",
             "a.txt", "sub/f.txt", "sub/../a.txt", ".", "missing.txt"]
    verdicts, _ = await adapter.judge_operands(names)
    assert verdicts == [ws.OPERAND_UNRESOLVED] * 5 + [None] * 4 + [ws.OPERAND_UNRESOLVED]
    facts = await adapter._facts(names, base=str(root))
    assert [f.unresolved for f in facts[:5]] == [ws.LOOKUP_LINK_UNCHECKED] * 5
    assert facts[-1].unresolved == ws.LOOKUP_UNCHECKED
    with pytest.raises(PathEscape, match="passes through a symlink"):
        await adapter.resolve("inside-link")
    assert await adapter.resolve("sub/f.txt") == str(root / "sub" / "f.txt")
    # A root reached through a symlink cannot be checked there either.
    os.symlink(str(root), Path(os.path.realpath(tmp_path)) / "root-link")
    allowed = (os.path.realpath(tmp_path),)
    with pytest.raises(ws.RootRefused, match="passes through a symlink"):
        await ws.validate_remote_root(
            executor, str(Path(os.path.realpath(tmp_path)) / "root-link"),
            python="no-such-python-xyz", allowed_roots=allowed)


def test_the_fallback_row_says_which_kind_of_unresolved():
    rows = ws._parse_resolve_output(
        b"N/r/a\x0010010\x00\x00/r/b\x0000001\x00\x00/r/c\x0011012\x00\x00",
        ["/r/a", "/r/b", "/r/c"], root="/r")
    assert [row.unresolved for row in rows] == [None, ws.LOOKUP_UNCHECKED,
                                                ws.LOOKUP_LINK_UNCHECKED]


# =============================================================================
# confirmed[3]: the cost of the lookup
# =============================================================================

# The round-25 walk, word for word: the meaning the new one must keep.
_ROUND_25_WALK = '''
def real_path(path):
    todo = path.split("/")
    todo.reverse()
    done = "/"
    links = 0
    why = None
    while todo:
        name = todo.pop()
        if name in ("", "."):
            continue
        if name == "..":
            done = os.path.dirname(done)
            continue
        step = os.path.join(done, name)
        target = None
        try:
            if stat.S_ISLNK(os.lstat(step).st_mode):
                links += 1
                if links > 40:
                    raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
                target = os.readlink(step) or None
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTDIR) and why is None:
                why = exc.strerror or "the lookup failed"
        if target is None:
            done = step
            continue
        if target.startswith("/"):
            done = "/"
        todo.extend(reversed(target.split("/")))
    return done, why
'''


def _freeze_layout(tmp_path: Path, units: int = 155) -> Path:
    """The finding's workspace: one symlink `L` whose long target comes
    back to the folder holding it."""
    root, _ = _workspace(tmp_path)
    (root / "a").mkdir()
    (root / "x").mkdir()
    os.symlink("a/.." + "/a/.." * units, root / "L")
    return root


class _Counting:
    """Counts os.lstat calls while installed."""

    def __init__(self, monkeypatch):
        self.calls = 0
        real = os.lstat

        def lstat(path, *args, **kwargs):
            self.calls += 1
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", lstat)


def test_a_link_met_again_is_not_expanded_again(tmp_path, monkeypatch):
    """`L` has a 156-step target. Met 30 times in one path, the round-25
    walk paid 30 x 156 lstats; now the first meeting pays and each later
    one costs a single lstat."""
    root = _freeze_layout(tmp_path)
    path = str(root) + "/L" * 30 + "/a.txt"
    counter = _Counting(monkeypatch)
    real, why = LOOKUP["real_path"](path)
    assert (real, why) == (str(root / "a.txt"), None)
    assert counter.calls < len(root.parts) + 156 + 30 + 10, counter.calls


def test_one_batch_expands_a_link_once_for_all_its_paths(tmp_path, monkeypatch):
    """One batch of lookups (one command's operands) shares what it learned
    about each link, so ten DIFFERENT long links cost their targets once in
    all, not once for each operand."""
    root, _ = _workspace(tmp_path)
    (root / "a").mkdir()
    for index in range(10):
        os.symlink("a/.." + "/a/.." * 100, root / f"L{index}")
    chain = "/".join(f"L{index}" for index in range(10))
    shared = LOOKUP["new_lookups"]()
    counter = _Counting(monkeypatch)
    for index in range(50):
        row = LOOKUP["path_lookup"](f"{root}/{chain}/f{index}", shared)
        assert row[0] == str(root / f"f{index}") and row[5] is None
    # 10 targets of 101 lstats once, then about 10 + depth lstats a path
    # (plus the kernel's own lstat of the path as written).
    assert counter.calls < 10 * 101 + 50 * (10 + len(root.parts) + 4), counter.calls
    # The budget is charged as the kernel walks: every target, every time.
    used = LOOKUP["LOOKUP_MAX_STEPS"] - shared["left"]
    assert used > 50 * 10 * 202, used


def test_the_new_walk_means_what_the_round_25_walk_meant(tmp_path):
    """Same real path and the same "resolved or not" on every path of a
    link-heavy zoo, the link limit included: a link taken from the batch's
    memory still counts every link its target passed through."""
    old: dict = {"os": os, "stat": statmod, "errno": errno}
    exec(_ROUND_25_WALK, old)
    base = Path(os.path.realpath(tmp_path)) / "zoo"
    (base / "d" / "e").mkdir(parents=True)
    (base / "d" / "f.txt").write_text("x\n")
    os.symlink("d/..", base / "one")                 # 1 link
    os.symlink("one/one/one", base / "three")        # 4 links each time
    os.symlink("three/d/e/../../three", base / "nine")
    os.symlink("loop-b", base / "loop-a")
    os.symlink("loop-a", base / "loop-b")
    os.symlink("missing/../d", base / "via-missing")
    os.symlink(str(base / "d"), base / "abs")
    paths = []
    for count in (1, 2, 9, 10, 11, 39, 40, 41, 45):
        paths.append("/".join(["one"] * count) + "/d/f.txt")
    for count in (1, 9, 10, 11, 12):
        paths.append("/".join(["three"] * count) + "/d")
    for count in (1, 4, 5, 6):
        paths.append("/".join(["nine"] * count) + "/d/e")
    paths += ["loop-a/x", "one/loop-a", "via-missing/f.txt", "abs/../abs/e/..",
              "one/abs/f.txt/below", "three/missing/../one/d", "d/./e/../f.txt",
              "one/three/nine/abs", "nine/one/three/loop-b/one"]
    shared = LOOKUP["new_lookups"]()
    for rel in paths:
        path = str(base / rel)
        expected_real, expected_why = old["real_path"](path)
        for memory in (None, shared, shared):        # alone, then from the batch's memory
            real, why = LOOKUP["real_path"](path, memory)
            assert why == expected_why, (rel, why, expected_why)
            if expected_why is None:
                assert real == expected_real, rel
    # The limit really was exercised on both sides of it.
    assert old["real_path"](str(base / ("one/" * 40) / "d"))[1] is None
    assert old["real_path"](str(base / ("one/" * 41) / "d"))[1] == os.strerror(errno.ELOOP)


async def _judge_while_ticking(adapter, operands):
    """(verdicts, the longest gap between a second task's 10 ms ticks,
    seconds taken) for one judge_operands call."""
    gaps: list[float] = []
    stop = asyncio.Event()

    async def ticker():
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    tick = asyncio.create_task(ticker())
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    try:
        verdicts, _ = await adapter.judge_operands(operands)
    finally:
        took = time.perf_counter() - started
        stop.set()
        await tick
    return verdicts, max(gaps), took


async def test_judging_a_command_does_not_stall_the_event_loop(tmp_path):
    """The finding's command, smaller: `cd (L/x/..) x 31 && cat f0 .. f29`
    (the classifier joins the `cd` target onto each operand). A second task
    ticks every 10 ms while the command is judged; before the fix it stood
    still for five seconds, because the lookups ran on the event loop."""
    root = _freeze_layout(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    chain = "/".join(["L/x/.."] * 31)
    operands = [f"{chain}/f{index}" for index in range(30)]
    verdicts, stall, took = await _judge_while_ticking(adapter, operands)
    assert stall < 1.0, f"the event loop stood still for {stall:.2f} s"
    assert took < 3.0, f"judging took {took:.2f} s"
    # Each of these paths passes the 157 names of L's target 31 times, as
    # the kernel would: together they are past the budget of one command,
    # so the command asks. Whatever was judged before the budget ran out
    # was judged free, as before; nothing is judged after it.
    assert set(verdicts) == {None, ws.OPERAND_UNRESOLVED}, verdicts
    first = verdicts.index(ws.OPERAND_UNRESOLVED)
    assert set(verdicts[first:]) == {ws.OPERAND_UNRESOLVED}

    # The same shape inside the budget (5 passes, not 31) is still judged
    # free: every `..` here steps out of a plain folder (x).
    chain = "/".join(["L/x/.."] * 5)
    operands = [f"{chain}/f{index}" for index in range(30)]
    verdicts, stall, took = await _judge_while_ticking(adapter, operands)
    assert verdicts == [None] * 30
    assert stall < 1.0 and took < 3.0, (stall, took)


class _Recording(LocalWorkspaceAdapter):
    """Records the paths each lookup batch was asked about."""

    def __init__(self, root):
        super().__init__(root)
        self.batches: list[list[str]] = []

    async def _facts(self, paths, *, base, walk=()):
        self.batches.append(list(paths))
        return await super()._facts(paths, base=base, walk=walk)


async def test_each_path_of_a_command_is_looked_up_once(tmp_path):
    """Operands after one `cd` share its `..` step folders, and a command
    may name one path twice: each distinct path is asked about once."""
    root, _ = _workspace(tmp_path)
    (root / "x" / "y").mkdir(parents=True)
    (root / "x" / "y" / "f.txt").write_text("x\n")
    os.symlink("x", root / "link")
    adapter = _Recording(root)
    # The classifier joins a `cd` target onto the operands after it.
    chain = "/".join(["x/y/../.."] * 10)                  # 20 `..`, back at the root
    operands = [f"{chain}/f{index}" for index in range(40)]
    verdicts, _ = await adapter.judge_operands(operands)
    assert verdicts == [None] * 40
    asked = adapter.batches[-1]
    assert len(asked) == len(set(asked))
    # 40 operands and the two folders the `..`s step out of (x/y and x).
    assert len(asked) == 42, len(asked)

    # Sharing a lookup never shares a verdict it should not: the same path
    # as a plain operand and as a recursive start, twice, and a `..` after
    # a symlink beside one after a plain folder.
    (root / "tree" / "nested" / ".git").mkdir(parents=True)
    verdicts, starts = await adapter.judge_operands(
        ["tree", "tree", "a.txt", "link/../a.txt", "x/../a.txt", "a.txt"],
        recursive=["tree", "x", "tree"])
    assert verdicts == [None, None, None, ws.OPERAND_TWO_READINGS, None, None]
    assert starts == [ws.OPERAND_HOLDS_GIT_DIR, None, ws.OPERAND_HOLDS_GIT_DIR]
    assert len(adapter.batches[-1]) == len(set(adapter.batches[-1]))


@pytest.mark.parametrize("side", SIDES)
async def test_a_command_past_the_lookup_budget_asks(tmp_path, side, monkeypatch):
    """One batch may spend LOOKUP_MAX_STEPS name lookups in all. Past that
    the rest of its paths are unresolved, so the command asks and the file
    tools refuse: a hard cap, whatever the links look like."""
    root, _ = _workspace(tmp_path)
    monkeypatch.setattr(ws, "PATH_LOOKUP_SOURCE", ws.PATH_LOOKUP_SOURCE.replace(
        f"LOOKUP_MAX_STEPS = {LOOKUP['LOOKUP_MAX_STEPS']}", "LOOKUP_MAX_STEPS = 400"))
    assert "LOOKUP_MAX_STEPS = 400" in ws.PATH_LOOKUP_SOURCE
    small: dict = {"__name__": "small_budget_lookup"}
    exec(compile(ws.PATH_LOOKUP_SOURCE, "<small budget>", "exec"), small)
    monkeypatch.setattr(ws, "_LOCAL_PATH_LOOKUP", small)
    adapter = _adapter(side, root, tmp_path)
    operands = [f"g{index}/f{index}" for index in range(120)]
    verdicts, _ = await adapter.judge_operands(operands)
    assert verdicts[0] is None                              # judged while the budget lasted
    assert verdicts[-1] == ws.OPERAND_UNRESOLVED, verdicts[-5:]
    first = verdicts.index(ws.OPERAND_UNRESOLVED)
    assert set(verdicts[:first]) == {None}
    assert set(verdicts[first:]) == {ws.OPERAND_UNRESOLVED}  # nothing after it is believed
    facts = await adapter._facts(operands, base=str(root))
    assert facts[-1].unresolved == small["LOOKUP_OVER_BUDGET"]
    # One path of its own is far inside the budget.
    assert await adapter.resolve("a.txt") == str(root / "a.txt")


def test_an_ordinary_command_is_far_inside_the_budget(tmp_path):
    """300 operands twelve folders deep cost a few thousand lookups; the
    budget is LOOKUP_MAX_STEPS."""
    root, _ = _workspace(tmp_path)
    deep = root.joinpath(*[f"d{index}" for index in range(12)])
    deep.mkdir(parents=True)
    shared = LOOKUP["new_lookups"]()
    for index in range(300):
        assert LOOKUP["path_lookup"](str(deep / f"f{index}"), shared)[5] is None
    used = LOOKUP["LOOKUP_MAX_STEPS"] - shared["left"]
    assert 300 * 12 <= used < LOOKUP["LOOKUP_MAX_STEPS"] // 20, used


def test_every_name_counts_toward_the_budget():
    """The cap is on the work, whatever the names are: a path of nothing
    but "." and ".." ends at the budget too, and says so."""
    for filler in ("./", "../", "/"):
        started = time.perf_counter()
        real, why = LOOKUP["real_path"]("/" + filler * (LOOKUP["LOOKUP_MAX_STEPS"] + 10) + "x")
        assert why == LOOKUP["LOOKUP_OVER_BUDGET"], filler
        assert time.perf_counter() - started < 5.0
    assert str(LOOKUP["LOOKUP_MAX_STEPS"]) in LOOKUP["LOOKUP_OVER_BUDGET"]
    assert len(LOOKUP["LOOKUP_OVER_BUDGET"]) < 200 and len(LOOKUP["LOOKUP_PROC_OR_DEV"]) < 200


def test_the_resolver_program_is_plain_python_36_and_shares_one_batch():
    ast.parse(ws.PATH_LOOKUP_SOURCE, feature_version=(3, 6))
    script = ws.remote_resolve_script(["/tmp"], root="/")
    start = script.index("exec ")
    words = shlex.split(script[start:script.index("\nfi\n", start)])
    program = words[words.index("-c") + 1]
    ast.parse(program, feature_version=(3, 6))
    assert "new_lookups()" in program and "path_lookup(p, SHARED)" in program


# =============================================================================
# confirmed[5]: the Docker mount scan and a `.git` it could not look at
# =============================================================================


def _git_dir_in(fd: int) -> None:
    os.mkdir(".git", dir_fd=fd)
    git = os.open(".git", os.O_RDONLY, dir_fd=fd)
    try:
        for name in ("objects", "refs", "hooks"):
            os.mkdir(name, dir_fd=git)
        for name, text in (("HEAD", "ref: refs/heads/main\n"), ("config", "[core]\n")):
            handle = os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=git)
            os.write(handle, text.encode())
            os.close(handle)
    finally:
        os.close(git)


@pytest.mark.parametrize("short_by", [4, 12])
def test_the_docker_scan_refuses_a_git_dir_just_past_path_max(tmp_path, short_by):
    """The finding (short_by=4): the parent folder can be listed (its path
    fits), the nested `.git` in it cannot be looked at (its path is
    PATH_MAX + 1). Before the fix the scan returned the root's own `.git`
    and nothing else: the nested one neither mounted read-only nor refused.

    short_by=12: the `.git` itself still fits, its `commondir` does not, so
    whether it has a common dir to protect as well cannot be read."""
    root, _ = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX - short_by)
    _in_deepest(root, names, _git_dir_in)
    parent = str(root) + "/" + "/".join(names)
    assert len(parent) == PATH_MAX - short_by and os.listdir(parent) == [".git"]
    assert os.path.isdir(parent + "/.git") == (short_by == 12)
    with pytest.raises(WorkspaceUnavailable, match="cannot look inside .*too long"):
        ws.git_metadata_to_protect(str(root))
    if short_by == 4:
        # The pin check's reading of the same entry is unchanged: None, "broken".
        assert ws.where_git_entry_leads(parent + "/.git") is None


def test_a_deep_git_dir_that_can_still_be_looked_at_is_protected(tmp_path):
    """The other side of the line: everything about the nested `.git` can
    be looked up, so it is listed (to be mounted read-only), not refused."""
    root, _ = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX - 40)
    _in_deepest(root, names, _git_dir_in)
    parent = str(root) + "/" + "/".join(names)
    assert ws.git_dirs_to_protect(str(root)) == sorted([str(root / ".git"),
                                                        parent + "/.git"])


def test_the_docker_scan_refuses_a_gitfile_it_could_not_read(tmp_path):
    """The same for a `.git` FILE: where it points is not known, so the git
    directory it names cannot be kept read-only."""
    root, _ = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX - 4)

    def gitfile(fd):
        handle = os.open(".git", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd)
        os.write(handle, b"gitdir: ../elsewhere\n")
        os.close(handle)

    _in_deepest(root, names, gitfile)
    with pytest.raises(WorkspaceUnavailable, match="cannot look inside .*too long"):
        ws.git_metadata_to_protect(str(root))


def test_the_docker_scan_refuses_a_folder_whose_markers_it_could_not_check(tmp_path):
    """Same class, the shape rule: a worktree's git dir under another name
    (HEAD and commondir, no subfolder) in a folder that can be listed but
    whose entries cannot be looked up by path. "Could not check for HEAD"
    was read as "no HEAD"."""
    root, _ = _workspace(tmp_path)
    names = _deep_folders(root, PATH_MAX - 3)

    def markers(fd):
        for name, text in (("HEAD", "ref: refs/heads/main\n"), ("commondir", "../..\n")):
            handle = os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd)
            os.write(handle, text.encode())
            os.close(handle)

    _in_deepest(root, names, markers)
    with pytest.raises(WorkspaceUnavailable, match="cannot look inside .*too long"):
        ws.git_metadata_to_protect(str(root))


def _nested(root: Path) -> dict[str, Path]:
    """A nested clone, a gitfile with its separate git dir, and a worktree
    git dir whose commondir names a third git dir."""
    made = {}
    made["clone"] = root / "vendor" / "dep" / ".git"
    for name in ("objects", "refs"):
        (made["clone"] / name).mkdir(parents=True)
    (made["clone"] / "HEAD").write_text("ref: refs/heads/main\n")
    made["separate"] = root / "store" / "gitdata"
    made["common"] = root / "store" / "common"
    for git_dir in (made["separate"], made["common"]):
        for name in ("objects", "refs"):
            (git_dir / name).mkdir(parents=True)
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
    (made["separate"] / "commondir").write_text("../common\n")
    (root / "wt").mkdir()
    made["gitfile"] = root / "wt" / ".git"
    made["gitfile"].write_text("gitdir: ../store/gitdata\n")
    return made


def test_the_docker_scan_lists_ordinary_git_metadata_as_before(tmp_path):
    root, _ = _workspace(tmp_path)
    made = _nested(root)
    dirs, files = ws.git_metadata_to_protect(str(root))
    assert dirs == sorted(str(p) for p in (root / ".git", made["clone"],
                                           made["separate"], made["common"]))
    assert files == [str(made["gitfile"])]
    # What "leads nowhere" still means, and is still skipped: a gitfile
    # naming a folder that is not there, a `.git` that is an empty file,
    # and a missing commondir.
    (root / "gone").mkdir()
    (root / "gone" / ".git").write_text("gitdir: ../not-there\n")
    (root / "empty").mkdir()
    (root / "empty" / ".git").write_text("")
    dirs2, files2 = ws.git_metadata_to_protect(str(root))
    assert dirs2 == dirs
    assert files2 == sorted(files + [str(root / "gone" / ".git"),
                                     str(root / "empty" / ".git")])


@pytest.mark.parametrize("failing", ["commondir", "gitfile", "target", "git-dir"])
def test_the_docker_scan_refuses_any_lookup_that_failed(tmp_path, monkeypatch, failing):
    """Each lookup behind a `.git` entry, failing with something other than
    "nothing has that name": refused, never "leads nowhere". The same
    lookup answering ENOENT is an answer, and is not refused."""
    root, _ = _workspace(tmp_path)
    made = _nested(root)
    victim = {"commondir": str(made["separate"] / "commondir"),
              "gitfile": str(made["gitfile"]),
              "target": str(root / "wt" / ".." / "store" / "gitdata"),
              "git-dir": str(made["clone"])}[failing]
    real_open, real_stat = os.open, os.stat
    code = [errno.EACCES]

    def failing_open(path, *args, **kwargs):
        if failing in ("commondir", "gitfile") and str(path) == victim:
            raise OSError(code[0], os.strerror(code[0]), str(path))
        return real_open(path, *args, **kwargs)

    def failing_stat(path, *args, **kwargs):
        if failing in ("target", "git-dir") and isinstance(path, str) and path == victim \
                and kwargs.get("follow_symlinks", True):
            raise OSError(code[0], os.strerror(code[0]), path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", failing_open)
    monkeypatch.setattr(os, "stat", failing_stat)
    for errno_code in (errno.EACCES, errno.ENAMETOOLONG, errno.EIO):
        code[0] = errno_code
        with pytest.raises(WorkspaceUnavailable, match="cannot look inside") as caught:
            ws.git_metadata_to_protect(str(root))
        assert os.strerror(errno_code) in str(caught.value)
    # The pin check's callers keep their reading: a failed lookup is None.
    code[0] = errno.EACCES
    if failing == "commondir":
        assert ws.commondir_target(str(made["separate"])) is None
    elif failing in ("gitfile", "target"):
        assert ws.where_git_entry_leads(str(made["gitfile"])) is None
    if failing != "git-dir":
        # "Nothing has that name" is an answer: nothing is refused. (A
        # `.git` DIRECTORY that was listed and is then not there is not an
        # answer; see the next test.)
        code[0] = errno.ENOENT
        dirs, _ = ws.git_metadata_to_protect(str(root))
        assert str(root / ".git") in dirs and str(made["clone"]) in dirs


def test_a_listed_git_directory_that_then_leads_nowhere_is_refused(tmp_path, monkeypatch):
    """A `.git` the listing called a directory always stands for a git
    directory. If the lookup then says nothing is there, the scan does not
    know what is: refused, never skipped."""
    root, _ = _workspace(tmp_path)
    made = _nested(root)
    real_stat = os.stat

    def stat_gone(path, *args, **kwargs):
        if isinstance(path, str) and path == str(made["clone"]):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_gone)
    with pytest.raises(WorkspaceUnavailable, match="cannot look inside"):
        ws.git_metadata_to_protect(str(root))


def test_the_prompt_fact_is_absent_when_the_roots_git_could_not_be_read(tmp_path,
                                                                        monkeypatch):
    """docker_sandbox_git: "unavailable" means the root's `.git` leads
    outside the root. A lookup that failed is not that; the fact is absent
    (the sandbox then refuses every command, which says why)."""
    root, _ = _workspace(tmp_path)
    assert ws.docker_sandbox_git(str(root)) == "read_only"
    real_stat = os.stat

    def failing_stat(path, *args, **kwargs):
        if isinstance(path, str) and path == str(root / ".git"):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", failing_stat)
    assert ws.docker_sandbox_git(str(root)) is None
