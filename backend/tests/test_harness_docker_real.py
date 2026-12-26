"""Phase 129: the Docker sandbox against a real Docker.

Every other Docker test in this suite plays the docker CLI with a stand-in,
which cannot notice that docker refuses an option, prints something else or
behaves differently from what the stand-in's author expected. Docker mode
had shipped, as the default wherever Docker is installed, without one
command ever having run in it. These tests run the real thing: what the
sandbox promises (docs/agent-harness.md, "With Docker"), and one whole
agent session.

They need a Docker daemon and download small public images, so they are off
unless MANIFOLD_TEST_DOCKER=1. The `docker` job in .github/workflows/test.yml
sets it on every push. With it set, a Docker that cannot be used FAILS the
tests: a quiet skip would put us back where we started.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time

import pytest

from app.config import HarnessSettings
from app.harness import runtime as runtime_module
from app.harness import workspace as ws
from app.harness.workspace import (
    DockerExecutor,
    ProcessInfo,
    WorkspaceUnavailable,
    docker_missing_command_text,
    docker_usable,
)
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    git_test,
    isolate_home,
    make_git_repo,
    wait_run_end,
    wait_until,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("MANIFOLD_TEST_DOCKER") != "1",
    reason="needs a real Docker: set MANIFOLD_TEST_DOCKER=1")

IMAGE = HarnessSettings().sandbox_image
# Small, and not what anything else here uses, so its download is a real one.
TINY_IMAGE = "bash:5.2-alpine3.20"
NO_BASH_IMAGE = "busybox:1.37"
NODE_IMAGE = "node:22-slim"
ADMIN = {"principal": "root-admin", "role": "admin"}


def docker_cli(*args: str, input: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, input=input,
                          timeout=300)


def containers(name: str) -> str:
    """Every container of that name docker still knows, running or not."""
    return docker_cli("ps", "-aq", "--filter", f"name={name}").stdout.strip()


@pytest.fixture(scope="module", autouse=True)
def images():
    for image in (IMAGE, NO_BASH_IMAGE):
        pulled = docker_cli("pull", "-q", image)
        assert pulled.returncode == 0, pulled.stderr


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    (tmp_path / "outside.txt").write_text("not for the container\n")
    return make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})


@pytest.fixture
def box(repo):
    return DockerExecutor(IMAGE, os.path.realpath(repo))


async def run(box, script: str, *, timeout: float = 60, **kw):
    return await box.run(script, cwd=kw.pop("cwd", box.root), timeout=timeout, **kw)


# == what the sandbox promises ============================================================


async def test_docker_is_found_and_answers():
    probe = await docker_usable()
    assert probe.usable, probe.reason


async def test_a_command_runs_in_the_workspace_and_its_exit_code_comes_back(box):
    done = await run(box, "pwd; cat README.md; echo oops >&2; exit 7")
    assert (done.exit_code, done.stdout, done.stderr) == (7, f"{box.root}\nhello\n", "oops\n")
    assert not done.timed_out


async def test_files_it_makes_belong_to_the_user(box, repo):
    done = await run(box, "id -u; mkdir made; echo hi > made/a.txt")
    assert (done.exit_code, done.stdout) == (0, f"{os.getuid()}\n"), done.stderr
    made = (repo / "made" / "a.txt").stat()
    assert (made.st_uid, made.st_gid) == (os.getuid(), os.getgid())
    (repo / "made" / "a.txt").unlink()         # and the user can remove them


async def test_only_the_workspace_is_visible(box, tmp_path):
    done = await run(box, f"cat {tmp_path}/outside.txt; ls -A {tmp_path}; echo ~")
    assert done.stdout == "repo\n/tmp\n", done.stdout
    assert "No such file or directory" in done.stderr


async def test_there_is_no_network(box):
    done = await run(box, "tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' '; python3 -c \""
                          "import socket; socket.create_connection(('1.1.1.1', 53), 5)\"")
    assert done.stdout == "lo\n"
    assert done.exit_code == 1 and "Network is unreachable" in done.stderr


async def test_the_backends_secrets_never_reach_it(box, monkeypatch):
    monkeypatch.setenv("LAMBDA_API_KEY", "not-a-real-key")
    done = await run(box, "env")
    assert "MANIFOLD_HARNESS=1" in done.stdout
    assert "LAMBDA_API_KEY" not in done.stdout and "not-a-real-key" not in done.stdout


async def test_it_has_no_privileges_and_bounded_resources(box):
    done = await run(box, "grep -E '^(CapPrm|CapEff|CapBnd|NoNewPrivs)' /proc/self/status; "
                          "cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/pids.max")
    assert done.stdout.split() == [
        "CapPrm:", "0" * 16, "CapEff:", "0" * 16, "CapBnd:", "0" * 16, "NoNewPrivs:", "1",
        str(4 * 1024 ** 3), "512"], done.stderr


async def test_every_git_directory_is_read_only(box, repo):
    make_git_repo(repo / "vendor" / "lib", {"x.txt": "x\n"})
    before = (repo / ".git" / "config").read_bytes()
    done = await run(box, """
        for f in .git/config .git/hooks/post-checkout vendor/lib/.git/config; do
          (echo '[core] fsmonitor = evil' >> $f) 2>/dev/null && echo "wrote $f"
        done
        rm -rf .git 2>/dev/null; mv .git moved 2>/dev/null && echo moved
        echo fine > new.txt && echo done""")
    assert done.stdout == "done\n", done.stdout
    assert (repo / ".git" / "config").read_bytes() == before
    assert git_test(repo, "status", "--porcelain").stdout.decode().split() == [
        "??", "new.txt", "??", "vendor/"]


async def test_a_program_on_the_images_own_path_is_found(box):
    done = await run(box, "command -v python3")
    assert done.stdout == "/usr/local/bin/python3\n"


# == how a run ends ========================================================================


async def test_the_time_limit_ends_the_command_and_its_container(box):
    infos: list[ProcessInfo] = []
    done = await run(box, "echo begun; sleep 120", timeout=2, on_start=infos.append)
    assert done.timed_out and done.stdout == "begun\n"
    assert infos[0].kind == "docker" and not containers(infos[0].container_name)


async def test_a_command_that_needs_too_much_memory_says_so(repo):
    small = DockerExecutor(IMAGE, os.path.realpath(repo), memory="1g")
    done = await run(small, "python3 -c 'a = [bytearray(50_000_000) for _ in range(400)]'")
    assert done.exit_code == 137 and not done.timed_out
    assert done.memory_full.startswith("The sandbox was out of memory (it gets 1 GB at most)")
    done = await run(small, "sh -c 'kill -9 $$'")
    assert (done.exit_code, done.memory_full) == (137, None)


async def test_a_command_that_ignores_the_polite_stop_is_killed(box):
    done = await run(box, "trap '' TERM; echo begun; while :; do sleep 1; done", timeout=1)
    assert done.timed_out and done.stdout == "begun\n"


async def test_interrupting_a_command_removes_its_container(box):
    infos: list[ProcessInfo] = []
    seen: list[str] = []
    task = asyncio.create_task(run(box, "echo begun; sleep 120", on_start=infos.append,
                                   on_output=seen.append))
    await wait_until(lambda: "begun" in "".join(seen), timeout=30)
    assert containers(infos[0].container_name)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert infos[0].stop_confirmed is True and not containers(infos[0].container_name)
    # The workspace is free again at once.
    started = time.monotonic()
    assert (await run(box, "echo next")).stdout == "next\n"
    assert time.monotonic() - started < 15


async def test_what_a_command_leaves_running_ends_with_it(box):
    started = time.monotonic()
    done = await run(box, "sleep 120 & echo done")
    assert (done.exit_code, done.stdout) == (0, "done\n")
    assert time.monotonic() - started < 15


async def test_commands_on_one_folder_take_turns(box):
    script = "echo in >> log; sleep 1; echo out >> log"
    await asyncio.gather(run(box, script), run(DockerExecutor(IMAGE, box.root), script))
    assert (await run(box, "cat log")).stdout == "in\nout\nin\nout\n"


async def test_a_container_left_by_a_dead_backend_is_found_and_killed(box):
    name = "manifold-hx-00000001"
    argv = box.container_argv("sleep 120", cwd=box.root, timeout=100, name=name)
    left = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        await wait_until(lambda: docker_cli("ps", "-q", "--filter", f"name={name}")
                         .stdout.strip(), timeout=30)
        kill = runtime_module.HarnessRuntime._default_docker_kill
        assert kill(name) == (f"Its sandbox container {name} was still running and "
                              f"was killed.")
        left.wait(timeout=30)
        await wait_until(lambda: not containers(name), timeout=30)
        assert kill(name) == f"Its sandbox container {name} was no longer running."
    finally:
        left.kill()


# == images ==================================================================================


async def test_a_missing_program_is_named(box):
    done = await run(box, "npm --version")
    assert done.exit_code == 127
    said = docker_missing_command_text(IMAGE, done.stderr)
    assert said is not None and said.startswith(
        f"Error: 'npm' is not available in sandbox image {IMAGE}, and nothing can be "
        f"downloaded there"), done.stderr


async def test_a_missing_image_is_downloaded_outside_the_commands_time_and_output(repo):
    docker_cli("image", "rm", "-f", TINY_IMAGE)
    box = DockerExecutor(TINY_IMAGE, os.path.realpath(repo))
    seen: list[str] = []
    # Shorter than any download could be: the time limit is the command's.
    done = await run(box, "echo hi", timeout=3, on_output=seen.append)
    assert (done.exit_code, done.stdout, done.stderr) == (0, "hi\n", "")
    live = "".join(seen)
    assert live.startswith(f"Downloading the sandbox image {TINY_IMAGE}.")
    assert "Pulling" not in live and live.endswith("The sandbox image is ready.\nhi\n"), live
    # Gone behind our back: said plainly, then downloaded again.
    docker_cli("image", "rm", "-f", TINY_IMAGE)
    with pytest.raises(WorkspaceUnavailable) as gone:
        await run(box, "echo hi")
    assert "Docker did not start the sandbox container" in str(gone.value)
    assert "o such image" in str(gone.value) and "nothing was run" in str(gone.value)
    assert (await run(box, "echo again")).stdout == "again\n"


async def test_an_image_that_does_not_exist_is_refused_with_dockers_reason(repo):
    box = DockerExecutor("manifold-test/no-such-image:1", os.path.realpath(repo))
    with pytest.raises(WorkspaceUnavailable) as refused:
        await run(box, "echo hi")
    said = str(refused.value)
    assert said.startswith("Docker could not get the sandbox image "
                           "manifold-test/no-such-image:1: "), said
    assert "denied" in said and said.endswith("nothing was run"), said


async def test_an_image_without_bash_says_what_is_missing(repo):
    done = await run(DockerExecutor(NO_BASH_IMAGE, os.path.realpath(repo)), "echo hi")
    assert done.exit_code == 127 and done.stdout == ""
    said = docker_missing_command_text(NO_BASH_IMAGE, done.stderr)
    assert said is not None and said.startswith("Error: 'bash' is not available"), done.stderr
    assert "timeout, sh and bash" in said


async def test_an_image_built_to_start_an_app_still_runs_the_command(repo):
    built = docker_cli("build", "-q", "-t", "manifold-test-app", "-", input=(
        f"FROM {IMAGE}\nENV PATH=/opt/tools:$PATH\n"
        f'ENTRYPOINT ["python3", "-c", "print(\'the app started\')"]\n'))
    assert built.returncode == 0, built.stderr
    try:
        box = DockerExecutor("manifold-test-app", os.path.realpath(repo))
        assert (await run(box, "cat README.md; echo $PATH")).stdout.startswith(
            "hello\n/opt/tools:/usr/local/bin:")
    finally:
        docker_cli("image", "rm", "-f", "manifold-test-app")


# == a whole session =========================================================================

CALC = "def add(a, b):\n    return a - b\n"
CALC_TEST = ("import unittest\nfrom calc import add\n\n\n"
             "class T(unittest.TestCase):\n"
             "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")


async def test_an_agent_fixes_a_failing_test_without_asking_anyone(tmp_path, monkeypatch):
    """The reason Docker mode exists: tests run in the container without a
    card, and an edit that can be undone needs none either."""
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", {"calc.py": CALC, "test_calc.py": CALC_TEST})
    # Older than this second, as a project's files are. Python reuses its
    # compiled copy of a file whose size and whole-second time are the same,
    # and this edit keeps the size.
    os.utime(repo / "calc.py", (time.time() - 3600,) * 2)
    check = {"command": "python3 -m unittest -v"}
    model = ScriptedModel([
        Reply(tool_calls=[call("verify_workspace", check)]),
        Reply(tool_calls=[call("edit_file", {"path": "calc.py", "old_text": "a - b",
                                             "new_text": "a + b"})]),
        Reply(tool_calls=[call("verify_workspace", check)]),
        Reply(content="Fixed."),
    ])
    runtime = build_runtime(tmp_path, model, local_sandbox="docker")
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo)},
            **ADMIN)
        assert view["sandbox"] == "docker"
        await runtime.send_message(view["id"], "fix the test", **ADMIN)
        ended = await wait_run_end(runtime, view["id"], timeout=90)
        turns = runtime.db.list_harness_turns(view["id"])
        results = [t["content"] for t in turns if t["role"] == "tool"]
        assert ended["status"] == "completed", (ended["last_error"], results)
        assert results[0].startswith("FAILED (exit 1); unittest: "), results[0]
        assert results[2].startswith("PASSED (exit 0); unittest: "), results[2]
        assert runtime.db.pending_approvals() == []
        assert git_test(repo, "diff", "--name-only").stdout.decode() == "calc.py\n"
    finally:
        await runtime.stop()
        runtime.db.close()


async def test_a_node_project_runs_its_tests_in_the_image_its_owner_picked(
        tmp_path, monkeypatch):
    """What the per-session image is for: the default image has no Node, and
    nothing can be installed in the container."""
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", {
        "package.json": '{"name": "sum", "version": "1.0.0", "scripts": {"test": "node --test"}}\n',
        "sum.js": "module.exports = (a, b) => a + b;\n",
        "sum.test.js": 'const test = require("node:test");\n'
                       'const assert = require("node:assert");\n'
                       'test("adds", () => assert.equal(require("./sum")(2, 3), 5));\n'})
    for image, outcome in ((None, "Error: 'npm' is not available in sandbox image "),
                           (NODE_IMAGE, "PASSED (exit 0)")):
        model = ScriptedModel([
            Reply(tool_calls=[call("verify_workspace", {"command": "npm test"})]),
            Reply(content="Done.")])
        runtime = build_runtime(tmp_path, model, local_sandbox="auto")
        try:
            view = await runtime.create_session(
                {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo),
                 "sandbox": "docker", "sandbox_image": image}, **ADMIN)
            assert view["sandbox_image"] == (image or IMAGE)
            await runtime.send_message(view["id"], "run the tests", **ADMIN)
            ended = await wait_run_end(runtime, view["id"], timeout=300)
            result, = [t["content"] for t in runtime.db.list_harness_turns(view["id"])
                       if t["role"] == "tool"]
            assert ended["status"] == "completed" and result.startswith(outcome), result
        finally:
            await runtime.stop()
            runtime.db.close()


async def test_interrupting_a_session_ends_its_container(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", {
        "test_slow.py": "import time, unittest\n\n\nclass T(unittest.TestCase):\n"
                        "    def test_slow(self):\n        time.sleep(120)\n"})
    model = ScriptedModel([Reply(tool_calls=[
        call("verify_workspace", {"command": "python3 -m unittest"})])])
    runtime = build_runtime(tmp_path, model, local_sandbox="docker")
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo)},
            **ADMIN)
        await runtime.send_message(view["id"], "run the tests", **ADMIN)
        alive = "manifold-hx-"
        await wait_until(lambda: docker_cli("ps", "-q", "--filter", f"name={alive}")
                         .stdout.strip(), timeout=60)
        await runtime.interrupt(view["id"], **ADMIN)
        await wait_run_end(runtime, view["id"], timeout=60)
        assert not containers(alive)
    finally:
        await runtime.stop()
        runtime.db.close()
