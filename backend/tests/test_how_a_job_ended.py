"""How a job ended is what its container says, not the program that waits for it.

Phase 230, seen with a real Docker on a real Ubuntu. `killall -9 docker` ends
the program that waits; the container runs on, and the job read "failed" while
it still used the GPU. And a job that filled the machine's memory said "container
exited 137", which is also what `docker rm -f` leaves behind.

These run the real shell code against a stand-in for Docker that answers as the
real one did."""

import asyncio
import os
import signal
import subprocess
import sys
import time

import pytest

from app import dispatcher as disp
from tests.test_cancel import (  # noqa: F401 - rig is a fixture
    LocalNode, LocalProcess, needs_a_shell, rig)

pytestmark = needs_a_shell

DOCKER = """#!{python}
import os, pathlib, signal, subprocess, sys, time
STATE, args = pathlib.Path({state!r}), sys.argv[1:]

def at(name, kind):
    return STATE / (name + "." + kind)

def event(name, line):
    with open(at(name, "events"), "a") as f:
        f.write(line + "\\n")

def ended(name, code):
    event(name, "die " + str(code))
    at(name, "code").write_text(str(code))
    at(name, "up").unlink()

def follow(name, since):
    seen = 0
    while True:
        up = at(name, "up").exists()
        lines = at(name, "out").read_text().splitlines()
        for line in lines[seen:]:
            when, text = line.split(" ", 1)
            if int(when) >= since:
                print(text, flush=True)
        seen = len(lines)
        if not up:
            return
        time.sleep(0.05)

trouble = STATE / "trouble"      # what goes wrong with the download, one line per try
if args[0] == "run":
    name = args[args.index("--name") + 1]
    with open(STATE / "runs", "a") as f:
        f.write(name + "\\n")
    left = trouble.read_text().splitlines() if trouble.exists() else []
    if left:
        trouble.write_text("".join(line + "\\n" for line in left[1:]))
        print("Unable to find image 'img' locally", file=sys.stderr)
        print("docker: Error response from daemon: " + left[0], file=sys.stderr)
        print("\\nRun 'docker run --help' for more information", file=sys.stderr)
        sys.exit(125)
    trouble.unlink(missing_ok=True)
    at(name, "out").touch()
    at(name, "up").touch()
    # As with the real one, nothing in its command line has the job's name.
    subprocess.Popen([sys.executable, __file__, "container"], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL,
                     env=dict(os.environ, NAME=name, WORK=args[-1]))
    at(name, "client").write_text(str(os.getpid()))
    follow(name, 0)
    sys.exit(int(at(name, "code").read_text()))
if args[0] == "container":
    name = os.environ["NAME"]
    at(name, "pid").write_text(str(os.getpid()))
    work = subprocess.Popen(["bash", "-c", os.environ["WORK"]], text=True,
                            stdout=subprocess.PIPE)
    with open(at(name, "out"), "a", buffering=1) as out:
        for line in work.stdout:
            if line == "TAKES ALL MEMORY\\n":
                event(name, "oom <no value>")
                ended(name, 137)
                sys.exit()
            out.write(str(int(time.time())) + " " + line)
    ended(name, work.wait())
elif args[0] == "image":
    sys.exit(1 if trouble.exists() else 0)
elif args[0] == "inspect":
    if not at(args[-1], "up").exists():
        sys.exit(1)
    print("true" if "Running" in args[2] else "running")
elif args[0] == "logs":
    follow(args[-1], int(args[args.index("--since") + 1]))
elif args[0] == "events":
    if (STATE / "forgotten").exists():
        sys.exit()
    name = [a for a in args if a.startswith("container=")][0].split("=")[1]
    wanted = [a.split("=")[1] for a in args if a.startswith("event=")]
    time.sleep(max(0, int(args[args.index("--until") + 1]) - time.time()))
    for line in at(name, "events").read_text().splitlines():
        if line.split()[0] in wanted:
            print(line)
elif args[0] == "rm" and at(args[-1], "up").exists():
    os.killpg(int(at(args[-1], "pid").read_text()), signal.SIGKILL)
    event(args[-1], "kill <no value>")
    ended(args[-1], 137)
"""

COUNT = "for i in 1 2 3 4 5 6; do echo line $i; sleep 0.5; done; exit "


class SshProcess(LocalProcess):
    """asyncssh says at once that a signal ended the command, also while
    something still holds its output open."""

    @property
    def exit_status(self):
        code = self._proc.returncode
        return code if code is None or code >= 0 else -1

    @exit_status.setter
    def exit_status(self, _code):
        pass

    def close(self):
        pass


class SshNode(LocalNode):
    async def create_process(self, command):
        return SshProcess((await super().create_process(command))._proc)


class Machine:
    def __init__(self, root):
        self.state, self.logs = root / "state", root / "task-logs"
        (root / "bin").mkdir()
        self.state.mkdir()
        docker = root / "bin/docker"
        docker.write_text(DOCKER.format(python=sys.executable, state=str(self.state)))
        docker.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{root}/bin:{os.environ['PATH']}")
        self.node = SshNode(self.env)
        self.shells = []            # what start() ran, each in a group of its own

    def wrapped(self, task_id: str, work: str) -> str:
        name = f"manifold-task-{task_id}"
        return disp.wrap_remote_command(
            f"docker run --rm --name {name} img '{work}'", self.log(task_id),
            ensure_dirs=[str(self.logs)], require_mount=None, container_name=name,
            image="img")

    def log(self, task_id: str) -> str:
        return str(self.logs / f"{task_id}.log")

    def on(self, command: str) -> str:
        return subprocess.run(["bash", "-c", command], env=self.env, text=True,
                              capture_output=True, timeout=30).stdout.strip()

    def how(self, task_id: str) -> str:
        return self.on(disp.job_state_command(
            task_id, str(self.logs / f"{task_id}.exit"))).splitlines()[-1]

    def until(self, look, seconds=15):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if got := look():
                return got
            time.sleep(0.05)
        raise AssertionError("it did not happen")

    def says(self, task_id: str, line: str):
        log = self.logs / f"{task_id}.log"
        return self.until(lambda: log.exists() and line in log.read_text().splitlines())


@pytest.fixture
def machine(tmp_path):
    it = Machine(tmp_path)
    yield it
    it.node.cleanup()
    # The groups of the shells too: a `tail` whose shell was killed ran on for
    # ever, four more after each run of the tests.
    for pid in [*it.shells, *(f.read_text() for f in it.state.glob("*.pid"))]:
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


async def run_job(rig, machine, work, meanwhile=None):   # noqa: F811
    d, orch, queue = rig
    orch.connections["i-local"] = machine.node
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-local")
    d.db.set_task_storage_mode(task_id, "scratch")
    job = asyncio.create_task(d._run_attempts(
        queue.get(task_id), task_id, "i-local", machine.node,
        machine.wrapped(task_id, work), None, machine.log(task_id), []))
    if meanwhile:
        await asyncio.to_thread(meanwhile, task_id)
    await asyncio.wait_for(job, 30)
    lines = [row["line"] for row in queue.get_logs(task_id)]
    return queue.get(task_id), lines


@pytest.mark.parametrize("code", [0, 3])
async def test_a_job_goes_on_without_the_program_that_waits_for_it(rig, machine, code):  # noqa: F811
    def kill(task_id):
        machine.says(task_id, "line 2")
        pid = (machine.state / f"manifold-task-{task_id}.client").read_text()
        os.kill(int(pid), signal.SIGKILL)
    row, lines = await run_job(rig, machine, f"{COUNT}{code}", kill)
    assert row["exit_code"] == code
    assert row["status"] == ("failed" if code else "succeeded")
    assert row["error"] == ("container exited 3. Its log ends with: line 6" if code else None)
    # Nothing is missing. What came in the second of the break may come twice.
    assert {f"line {i}" for i in range(1, 7)} <= set(lines)


async def test_a_job_whose_shells_were_all_killed_is_followed_again(
        rig, machine, monkeypatch):   # noqa: F811
    monkeypatch.setattr(disp, "task_log_dir", lambda filesystem: str(machine.logs))
    monkeypatch.setattr(disp, "LOOK_AGAIN_SECONDS", 0.5)
    row, lines = await run_job(rig, machine, f"{COUNT}4",
                               lambda task_id: kill_every_shell(machine, task_id))
    assert (row["status"], row["error"]) == (
        "failed", "container exited 4. Its log ends with: line 6")
    assert "[manifold] a signal ended the job's shell; reattached" in lines
    assert {f"line {i}" for i in range(1, 7)} <= set(lines)


async def test_a_job_that_filled_the_memory_says_so(rig, machine):   # noqa: F811
    row, lines = await run_job(rig, machine, "echo hello; echo TAKES ALL MEMORY")
    assert row["exit_code"] == 137
    assert row["error"] == f"container exited 137: {disp.MEMORY_FULL}"
    assert "hello" in lines


async def test_a_job_that_was_stopped_on_the_machine_says_so(rig, machine):   # noqa: F811
    def remove(task_id):
        machine.says(task_id, "line 1")
        machine.on(f"docker rm -f manifold-task-{task_id}")
    row, _ = await run_job(rig, machine, f"{COUNT}0", remove)
    assert row["error"] == f"container exited 137: {disp.STOPPED_THERE}"


@pytest.mark.parametrize("age,restarted", [("0", True), ("86400", False), ("", False)])
async def test_a_job_that_ended_with_docker_says_so(rig, machine, age, restarted):  # noqa: F811
    """A restarted Docker knows nothing of the job any more, and `docker run`
    ends with 137 or 125. "": a machine that does not say how old it is."""
    ps = machine.state.parent / "bin/ps"
    ps.write_text(f"#!/bin/sh\n[ \"$*\" = '-o etimes= -C dockerd' ] && echo '  {age}'\n")
    ps.chmod(0o755)

    def restart(task_id):
        machine.says(task_id, "line 4")
        (machine.state / "forgotten").touch()
        machine.on(f"docker rm -f manifold-task-{task_id}")
    row, _ = await run_job(rig, machine, f"{COUNT}0", restart)
    assert row["error"] == "container exited 137" + (
        f": {disp.DOCKER_RESTARTED}" if restarted else "")


async def test_a_job_that_failed_by_itself_gets_no_reason(rig, machine):   # noqa: F811
    row, lines = await run_job(rig, machine, "exit 137")
    assert row["error"] == "container exited 137"
    assert not any(why in line for line in lines
                   for why in (disp.MEMORY_FULL, disp.STOPPED_THERE))


def start(machine, task_id, work):
    machine.shells.append(subprocess.Popen(
        ["bash", "-c", machine.wrapped(task_id, work)], env=machine.env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True).pid)


def kill_every_shell(machine, task_id):
    machine.says(task_id, "line 2")
    machine.on(f"pkill -9 -f '[m]anifold-task-{task_id}'")


def test_the_log_goes_on_when_every_shell_of_a_job_was_killed(machine):
    start(machine, "t1", f"{COUNT}5")
    kill_every_shell(machine, "t1")
    assert machine.how("t1") == "running"
    machine.on(disp.follow_again_command("manifold-task-t1", machine.log("t1")))
    machine.says("t1", "line 6")
    assert machine.until(lambda: machine.how("t1") != "running" and machine.how("t1")) == "5"
    lines = (machine.logs / "t1.log").read_text().splitlines()
    assert {f"line {i}" for i in range(1, 7)} <= set(lines)


def test_without_its_shells_docker_still_knows_the_code(machine):
    start(machine, "t2", f"{COUNT}6")
    kill_every_shell(machine, "t2")
    machine.until(lambda: not (machine.state / "manifold-task-t2.up").exists())
    assert not (machine.logs / "t2.exit").exists()
    assert machine.how("t2") == "6"


@pytest.mark.parametrize("path", ["", "/usr/bin/"])
def test_a_job_that_is_followed_gets_no_second_shell(machine, path):
    start(machine, "t3", f"{COUNT}0")
    kill_every_shell(machine, "t3")
    client = subprocess.Popen(["bash", "-c", (
        f"exec -a '{path}docker run --rm --name manifold-task-t3 img' sleep 20")])
    try:
        machine.until(lambda: "sleep" not in machine.on(
            f"ps -o command= -p {client.pid}"))
        machine.on(disp.follow_again_command("manifold-task-t3", machine.log("t3")))
        machine.until(lambda: not (machine.state / "manifold-task-t3.up").exists())
        time.sleep(1)
        assert "line 6" not in (machine.logs / "t3.log").read_text()
    finally:
        client.kill()
        client.wait()


def test_a_stop_while_docker_is_asked_leaves_the_code(machine):
    """A cancel, or the stop of a cluster group whose other member failed too."""
    start(machine, "t4", "exit 3")
    machine.until(lambda: (machine.state / "manifold-task-t4.code").exists())
    time.sleep(0.15)
    machine.on(disp.stop_task_command("t4"))
    assert machine.until(lambda: (machine.logs / "t4.exit").exists()
                         and (machine.logs / "t4.exit").read_text().strip()) == "3"
