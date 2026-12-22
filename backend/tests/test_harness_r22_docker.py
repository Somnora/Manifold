"""Phase 119, review round 22: the docker sandbox's mounts.

The sandbox finds the git directories to mount read-only with a walk, then
hands every path to docker BY NAME (`--mount src=<path>`), and the daemon
follows a symlink in a bind source when it mounts it. Container code can
replace any folder in a root it can write with a symlink. So a container
of another session on the same (or an enclosing) root that swapped a folder
between one run's walk and docker's mount got a host folder outside the
workspace mounted into that run's container (confirmed[1]).

The fix: at most one sandbox container at a time per workspace (a root and
every root at or inside it, or around it). A run waits, before its walk,
until no container that could write its root is alive, and holds the root
until its own container is known gone. Nothing that can swap a folder then
runs between the walk and the mount. The root itself is checked under the
same hold, because it is mounted by name too.

Nothing here runs Docker: the host executor under DockerExecutor is a fake
that records argv and plays the docker CLI.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.workspace import (
    DockerExecutor,
    ExecResult,
    LocalExecutor,
    ProcessInfo,
    WorkspaceUnavailable,
)
from tests.harness_support import isolate_home


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


class FakeCli(LocalExecutor):
    """Plays the docker CLI under a DockerExecutor. `docker run` reports its
    start and then waits for `finish` (set it to let the "container" exit)
    and returns `result`; `docker kill` answers `kill_result`. With
    `fail_to_start`, the CLI cannot be started at all (no process). Without
    `made_a_container`, docker refused before it made one."""

    def __init__(self, *, result: ExecResult | None = None,
                 kill_result: ExecResult | None = None, fail_to_start: bool = False,
                 made_a_container: bool = True):
        super().__init__()
        self.made_a_container = made_a_container
        self.finish = asyncio.Event()
        self.started = asyncio.Event()
        self.result = result or ExecResult(exit_code=0, stdout="", stderr="")
        self.kill_result = kill_result or ExecResult(exit_code=0, stdout="", stderr="")
        self.fail_to_start = fail_to_start
        self.calls: list[list[str]] = []

    async def run(self, argv, *, cwd, timeout, env=None, stdin=None, on_output=None,
                  on_start=None, max_output_bytes=ws.DEFAULT_MAX_OUTPUT_BYTES):
        if argv[1:3] == ["image", "inspect"]:
            return ExecResult(exit_code=0, stdout="sha256:1\n", stderr="")
        self.calls.append(list(argv))
        if argv[1:2] == ["kill"]:
            return self.kill_result
        if self.fail_to_start:
            raise FileNotFoundError(2, "No such file or directory", argv[0])
        if on_start is not None:
            on_start(ProcessInfo(kind="local", pid=4321, pgid=4321, start_time="t"))
        self.started.set()
        await self.finish.wait()
        if self.made_a_container:
            Path(argv[argv.index("--cidfile") + 1]).write_text("4c01db0b339c")
        return self.result


@pytest.fixture
def walks(monkeypatch):
    """The roots each walk (git_metadata_to_protect) ran for, in order."""
    seen: list[str] = []
    real = ws.git_metadata_to_protect

    def recording(root):
        seen.append(os.path.realpath(root))
        return real(root)

    monkeypatch.setattr(ws, "git_metadata_to_protect", recording)
    return seen


def _executor(root, cli: FakeCli) -> DockerExecutor:
    return DockerExecutor("img", str(root), docker="/fake/docker", host=cli)


async def _settle(seconds: float = 0.2) -> None:
    await asyncio.sleep(seconds)


async def test_a_run_on_the_same_root_waits_for_the_other_sessions_container(tmp_path, walks):
    # confirmed[1]: session B's container is alive (its command still
    # running) when session A starts a command on the same root. A's walk
    # and docker's mount of A's paths must not happen until B's container
    # has ended: B's code could swap a folder in between, and docker would
    # mount wherever the symlink points.
    root = tmp_path / "repo"
    root.mkdir()
    cli_b, cli_a = FakeCli(), FakeCli()
    run_b = asyncio.create_task(_executor(root, cli_b).run("pytest -q", cwd=str(root),
                                                           timeout=30))
    await asyncio.wait_for(cli_b.started.wait(), 5)
    assert len(walks) == 1
    run_a = asyncio.create_task(_executor(root, cli_a).run("ls", cwd=str(root), timeout=30))
    await _settle()
    assert len(walks) == 1, "A walked the root while B's container was alive"
    assert cli_a.calls == []
    cli_b.finish.set()
    await asyncio.wait_for(run_b, 5)
    await asyncio.wait_for(cli_a.started.wait(), 5)
    assert len(walks) == 2
    cli_a.finish.set()
    assert (await asyncio.wait_for(run_a, 5)).exit_code == 0


async def test_nested_roots_wait_for_each_other_and_separate_roots_do_not(tmp_path, walks):
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    cli_outer, cli_inner, cli_other = FakeCli(), FakeCli(), FakeCli()
    run_outer = asyncio.create_task(_executor(outer, cli_outer).run(
        "make", cwd=str(outer), timeout=30))
    await asyncio.wait_for(cli_outer.started.wait(), 5)
    run_inner = asyncio.create_task(_executor(inner, cli_inner).run(
        "make", cwd=str(inner), timeout=30))
    run_other = asyncio.create_task(_executor(other, cli_other).run(
        "make", cwd=str(other), timeout=30))
    # A root that shares no folder with a running container's root does
    # not wait; one inside it does.
    await asyncio.wait_for(cli_other.started.wait(), 5)
    await _settle()
    assert cli_inner.calls == []
    cli_outer.finish.set()
    await asyncio.wait_for(cli_inner.started.wait(), 5)
    cli_inner.finish.set()
    cli_other.finish.set()
    await asyncio.wait_for(asyncio.gather(run_outer, run_inner, run_other), 5)


async def test_a_root_replaced_by_a_symlink_is_refused_not_mounted(tmp_path):
    # Same class, no race needed: container code of a session on an
    # enclosing root can replace this session's root folder with a symlink
    # between runs. The root is mounted read-WRITE by name, so docker would
    # have mounted the link's target, a host folder outside the workspace.
    outer = tmp_path / "outer"
    sub = outer / "sub"
    sub.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    executor = DockerExecutor("img", str(sub), docker="/fake/docker")
    sub.rename(outer / "sub-old")
    os.symlink(outside, sub)
    with pytest.raises(WorkspaceUnavailable) as refused:
        executor.container_argv("ls", cwd=str(sub), timeout=5, name="n")
    assert "nothing was run" in str(refused.value)
    # A root that is gone is refused too, never mounted.
    os.unlink(sub)
    with pytest.raises(WorkspaceUnavailable):
        executor.container_argv("ls", cwd=str(sub), timeout=5, name="n")


async def test_an_unconfirmed_stop_keeps_the_root_until_the_container_must_be_gone(
        tmp_path, walks, monkeypatch):
    # A cancelled run whose `docker kill` could not be confirmed may leave
    # its container running until its own in-container timeout ends it
    # (timeout + kill grace). Until then no other run may walk the root.
    monkeypatch.setattr(ws, "SANDBOX_KILL_AFTER_SECONDS", 0)
    monkeypatch.setattr(ws, "DOCKER_CLIENT_GRACE_SECONDS", 0.0)
    root = tmp_path / "repo"
    root.mkdir()
    stuck = FakeCli(kill_result=ExecResult(exit_code=1, stdout="",
                                           stderr="Cannot connect to the Docker daemon"))
    first = asyncio.create_task(_executor(root, stuck).run("sleep 9", cwd=str(root),
                                                           timeout=2.0))
    await asyncio.wait_for(stuck.started.wait(), 5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    nxt = FakeCli()
    nxt.finish.set()
    second = asyncio.create_task(_executor(root, nxt).run("ls", cwd=str(root), timeout=30))
    await _settle(0.3)
    assert nxt.calls == [], "the root was walked while the old container may live"
    await asyncio.wait_for(second, 10)
    assert len(walks) == 2


async def test_a_docker_run_failure_keeps_the_root_like_an_unconfirmed_stop(
        tmp_path, monkeypatch):
    # Exit 125 is docker run's own failure (the daemon or the attach), after
    # which the container may still be running; a negative code means the
    # CLI was killed by a signal. Neither proves the container gone, so it
    # is told to stop (Phase 129), and the root stays held when that could
    # not be confirmed.
    monkeypatch.setattr(ws, "SANDBOX_KILL_AFTER_SECONDS", 0)
    monkeypatch.setattr(ws, "DOCKER_CLIENT_GRACE_SECONDS", 0.0)
    for code in (125, -9):
        root = tmp_path / f"repo{code}"
        root.mkdir()
        cli = FakeCli(result=ExecResult(exit_code=code, stdout="", stderr=""),
                      kill_result=ExecResult(exit_code=1, stdout="",
                                             stderr="Cannot connect to the Docker daemon"))
        cli.finish.set()
        await _executor(root, cli).run("true", cwd=str(root), timeout=1.5)
        assert [argv[1] for argv in cli.calls] == ["run", "kill"]
        nxt = FakeCli()
        nxt.finish.set()
        second = asyncio.create_task(_executor(root, nxt).run("ls", cwd=str(root),
                                                              timeout=30))
        await _settle(0.2)
        assert nxt.calls == [], code
        await asyncio.wait_for(second, 10)


async def test_ordinary_ends_release_the_root_at_once(tmp_path, walks):
    root = tmp_path / "repo"
    root.mkdir()
    # The container's own exit code (any, 124 and 127 included), a refused
    # walk, and a CLI that could not even be started: the next run starts
    # at once.
    for code in (0, 1, 124, 127):
        cli = FakeCli(result=ExecResult(exit_code=code, stdout="", stderr=""))
        cli.finish.set()
        await asyncio.wait_for(_executor(root, cli).run("true", cwd=str(root),
                                                        timeout=30), 1)
    with pytest.raises(FileNotFoundError):
        await asyncio.wait_for(_executor(root, FakeCli(fail_to_start=True)).run(
            "true", cwd=str(root), timeout=30), 1)
    with pytest.raises(WorkspaceUnavailable):
        await asyncio.wait_for(_executor(root, FakeCli()).run(
            "true", cwd=str(root / "a,b"), timeout=30), 1)
    # A cancel confirmed by `docker kill` releases it too.
    cli = FakeCli()
    task = asyncio.create_task(_executor(root, cli).run("sleep 9", cwd=str(root),
                                                        timeout=30))
    await asyncio.wait_for(cli.started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    last = FakeCli()
    last.finish.set()
    await asyncio.wait_for(_executor(root, last).run("true", cwd=str(root), timeout=30), 1)


async def test_a_run_cancelled_while_waiting_leaves_nothing_held(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    busy = FakeCli()
    running = asyncio.create_task(_executor(root, busy).run("make", cwd=str(root),
                                                            timeout=30))
    await asyncio.wait_for(busy.started.wait(), 5)
    waiting_cli = FakeCli()
    waiting = asyncio.create_task(_executor(root, waiting_cli).run(
        "ls", cwd=str(root), timeout=30))
    await _settle()
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert waiting_cli.calls == []
    busy.finish.set()
    await asyncio.wait_for(running, 5)
    nxt = FakeCli()
    nxt.finish.set()
    await asyncio.wait_for(_executor(root, nxt).run("true", cwd=str(root), timeout=30), 1)
