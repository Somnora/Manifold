"""Phase 129: getting the sandbox image, and docker's own failures, with a
stand-in for the docker CLI (tests/test_harness_docker_real.py runs the
same cases against a real one).

Before: a missing image was downloaded by `docker run` itself, inside the
command's time limit and with its progress in the command's output; and
when docker never made a container (no daemon, no image), its exit code
125 was reported as the command's, and the workspace stayed blocked for
the command's whole time limit.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.workspace import DockerExecutor, ExecResult, LocalExecutor, WorkspaceUnavailable
from tests.harness_support import isolate_home

NO_DAEMON = ("docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
             "Is the docker daemon running?\n\nRun 'docker run --help' for more information\n")


class FakeDocker(LocalExecutor):
    """Answers each docker subcommand from `answers`; `run` makes a
    container (writes its id file) unless `makes_containers` is False."""

    def __init__(self, *, has_image: bool = True, makes_containers: bool = True, **answers):
        super().__init__()
        self.has_image = has_image
        self.makes_containers = makes_containers
        self.answers = answers
        self.calls: list[tuple[str, float]] = []

    async def run(self, argv, *, cwd, timeout, env=None, stdin=None, on_output=None,
                  on_start=None, max_output_bytes=ws.DEFAULT_MAX_OUTPUT_BYTES):
        verb = argv[1]
        self.calls.append((verb, timeout))
        if verb == "image":
            return ExecResult(0 if self.has_image else 1, "", "")
        if verb == "pull":
            done = self.answers.get("pull", ExecResult(0, "", ""))
            self.has_image = done.exit_code == 0
            return done
        if verb == "run" and self.makes_containers:
            Path(argv[argv.index("--cidfile") + 1]).write_text("4c01db0b339c")
        return self.answers.get(verb, ExecResult(0, "", ""))

    def verbs(self) -> list[str]:
        return [verb for verb, _ in self.calls]


@pytest.fixture
def root(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    folder = tmp_path / "repo"
    folder.mkdir()
    return folder


def box(root, docker) -> DockerExecutor:
    return DockerExecutor("img:1", str(root), docker="/fake/docker", host=docker)


async def test_the_image_is_downloaded_once_with_its_own_time_limit(root):
    docker = FakeDocker(has_image=False)
    executor = box(root, docker)
    seen: list[str] = []
    for _ in range(2):
        await executor.run("true", cwd=str(root), timeout=5, on_output=seen.append)
    assert docker.verbs() == ["image", "pull", "run", "run"]
    limits = dict(docker.calls)
    assert limits["pull"] == ws.IMAGE_PULL_TIMEOUT_SECONDS and limits["run"] < 60
    # The person watching is told why the first command waits, once.
    assert "".join(seen).count("Downloading the sandbox image img:1") == 1


async def test_a_failed_download_runs_nothing_and_quotes_docker(root):
    docker = FakeDocker(has_image=False, pull=ExecResult(1, "", (
        "Error response from daemon: pull access denied for img, repository does not exist\n")))
    with pytest.raises(WorkspaceUnavailable) as refused:
        await box(root, docker).run("true", cwd=str(root), timeout=5)
    assert str(refused.value) == (
        "Docker could not get the sandbox image img:1: Error response from daemon: pull "
        "access denied for img, repository does not exist; nothing was run")
    assert "run" not in docker.verbs()
    slow = FakeDocker(has_image=False, pull=ExecResult(None, "", "", timed_out=True))
    with pytest.raises(WorkspaceUnavailable, match="took longer than 30 minutes"):
        await box(root, slow).run("true", cwd=str(root), timeout=5)


async def test_when_docker_makes_no_container_nothing_ran_and_nothing_is_blocked(root):
    docker = FakeDocker(makes_containers=False, run=ExecResult(125, "", NO_DAEMON))
    executor = box(root, docker)
    with pytest.raises(WorkspaceUnavailable) as refused:
        await executor.run("pytest", cwd=str(root), timeout=600)
    assert str(refused.value) == (
        "Docker did not start the sandbox container: Cannot connect to the Docker daemon at "
        "unix:///var/run/docker.sock. Is the docker daemon running?; nothing was run")
    # The next command starts at once (it used to wait out the time limit),
    # and asks about the image again, since it may be what was missing.
    docker.makes_containers = True
    docker.answers["run"] = ExecResult(0, "", "")
    done = await asyncio.wait_for(executor.run("true", cwd=str(root), timeout=600), 5)
    assert done.exit_code == 0 and docker.verbs() == ["image", "run", "image", "run"]


async def test_a_docker_that_never_answers_is_not_a_command_that_timed_out(root):
    docker = FakeDocker(makes_containers=False,
                        run=ExecResult(None, "", "", timed_out=True))
    with pytest.raises(WorkspaceUnavailable, match="did not answer within 5 seconds"):
        await box(root, docker).run("true", cwd=str(root), timeout=5)


async def test_a_container_docker_lost_sight_of_is_stopped(root):
    """docker run failed after it had made the container, or was killed: the
    command may still be running with nobody watching it."""
    for code in (125, -9):
        docker = FakeDocker(run=ExecResult(code, "", ""))
        executor = box(root, docker)
        assert (await executor.run("make", cwd=str(root), timeout=600)).exit_code == code
        assert docker.verbs() == ["image", "run", "kill"]
        await asyncio.wait_for(executor.run("true", cwd=str(root), timeout=600), 5)


@pytest.mark.parametrize("line, name", [
    ("bash: line 3: npm: command not found", "npm"),
    ("sh: 1: jest: not found", "jest"),                              # dash
    ("./t.sh: line 2: npm: not found", "npm"),                       # busybox
    ("manifold-hx: exec: line 0: bash: not found", "bash"),          # busybox, seen live
    ("manifold-hx: 1: exec: bash: not found", "bash"),               # dash
    ("/usr/bin/env: \u2018node\u2019: No such file or directory", "node"),
    ("env: node: No such file or directory", "node"),
    ("cat: notes.txt: No such file or directory", None),
    ("app: config: not found", None),                                # the program's own words
])
def test_every_shells_way_of_saying_it_names_the_missing_program(line, name):
    said = ws.docker_missing_command_text("img:1", f"some output\n{line}\n")
    if name is None:
        assert said is None
    else:
        assert said.startswith(f"Error: '{name}' is not available in sandbox image img:1, and ")


@pytest.mark.parametrize("said, gone", [
    ("Error response from daemon: No such container: manifold-hx-1", True),
    ("Error response from daemon: cannot kill container: manifold-hx-1: container "
     "4c01db0b339c is not running", True),
    ("Docker Desktop is not running", False),
    ("Cannot connect to the Docker daemon. Is the docker daemon running?", False),
])
async def test_only_docker_naming_the_container_proves_it_gone(root, said, gone):
    docker = FakeDocker(kill=ExecResult(1, "", said + "\n"))
    assert await box(root, docker)._kill("manifold-hx-1") is gone


# -- why a command was killed (Phase 232) ----------------------------------------------


async def test_a_command_that_reached_the_sandboxs_memory_limit_says_so(root):
    docker = FakeDocker(run=ExecResult(137, "", ""), events=ExecResult(0, "oom\n", ""))
    done = await box(root, docker).run("make", cwd=str(root), timeout=600)
    assert done.exit_code == 137
    assert done.memory_full.startswith("The sandbox was out of memory (it gets 4 GB at most)")
    assert docker.verbs() == ["image", "run", "events"]


@pytest.mark.parametrize("run, events, asked", [
    (ExecResult(137, "", ""), ExecResult(0, "", ""), True),             # kill -9
    (ExecResult(137, "", ""), ExecResult(1, "", "no daemon"), True),
    (ExecResult(137, "", "", duration_ms=5000), ExecResult(0, "oom\n", ""), False),   # its time was up
    (ExecResult(1, "", ""), ExecResult(0, "oom\n", ""), False),
])
async def test_no_reason_is_given_without_one(root, run, events, asked):
    docker = FakeDocker(run=run, events=events)
    done = await box(root, docker).run("make", cwd=str(root), timeout=5)
    assert done.memory_full is None and ("events" in docker.verbs()) is asked
